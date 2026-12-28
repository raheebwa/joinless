# SPDX-License-Identifier: MIT
"""The model's forward pass, for a processor without a GPU.

**What it computes.** A stack of layers, each an attention step and a gated MLP. Most layers
use linear attention, which reads a text left to right through a small memory
(:func:`~joinless.engine.deep.kernels.delta_rule`); every fourth one lets each token look at
the whole text, later tokens included. The last token then votes on the two answers.

**How it stays small and quick.** The large matrices hold one byte per number. What they
multiply is rounded to one byte as well, separately for each token, after dividing every
channel by how large it usually gets: a few channels are hundreds of times larger than the
rest, and would otherwise leave them no precision.

**How it uses several cores.** Each text is read by one thread, start to end, and several are
read at once. Splitting every operation over the cores instead costs more work in all, and has
the cores wait for each other thousands of times per text, which is slow on a machine that is
doing anything else.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import Tensor

from joinless.engine.deep.kernels import delta_rule
from joinless.engine.deep.weights import Weights

Matrix = Callable[[Tensor], Tensor]  # multiplies each row by a matrix

BUDGET = 1000  # tokens laid end to end in one pass
_ROWS = (
    1024  # what PyTorch is told to expect when it arranges a matrix; any count works
)


@dataclass(frozen=True, slots=True)
class Shape:
    """The sizes the forward pass needs, from the checkpoint's own ``text_config``."""

    kinds: tuple[str, ...]
    epsilon: float
    heads: int
    paired_heads: int  # heads for keys and values, each shared by several query heads
    head_size: int
    rotated: int  # leading numbers of a head that carry the position
    rotation_base: float
    delta_heads: int
    delta_key_heads: int
    delta_key_size: int
    delta_size: int

    @classmethod
    def of(cls, config: dict[str, Any]) -> Self:
        rotation = config["rope_parameters"]
        return cls(
            kinds=tuple(config["layer_types"]),
            epsilon=config["rms_norm_eps"],
            heads=config["num_attention_heads"],
            paired_heads=config["num_key_value_heads"],
            head_size=config["head_dim"],
            rotated=int(config["head_dim"] * rotation["partial_rotary_factor"]),
            rotation_base=rotation["rope_theta"],
            delta_heads=config["linear_num_value_heads"],
            delta_key_heads=config["linear_num_key_heads"],
            delta_key_size=config["linear_key_head_dim"],
            delta_size=config["linear_value_head_dim"],
        )


def scaled(x: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    """Root-mean-square normalisation."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon) * weight


def input_steps() -> int:
    """How finely an input may be rounded: steps from zero to its largest value.

    127 fills the byte. A processor without VNNI instructions adds two products in 16 bits
    and cuts off what does not fit, silently and badly, so there an input gets half of that.
    Asking the processor to do the worst case is surer than knowing every model.
    """
    ones = torch.ones(64, 64)
    product = Int8Matrix((ones * 127).to(torch.int8), ones[0] / 127, ones[0], 127)(ones)
    return 127 if torch.allclose(product, ones * 64, rtol=0.01) else 63


class Int8Matrix:
    """Multiplies by a matrix of bytes: ``weight * scale[:, None] * shrink``."""

    def __init__(
        self, weight: Tensor, scale: Tensor, shrink: Tensor, steps: int
    ) -> None:
        self._weight = torch.ops.onednn.qlinear_prepack(weight, [_ROWS, len(shrink)])
        self._scale = scale
        self._shrink = shrink
        self._zeros = torch.zeros(len(scale), dtype=torch.int64)
        self._steps = steps

    def __call__(self, x: Tensor) -> Tensor:
        x = x * self._shrink
        largest = x.abs().amax(1, keepdim=True).clamp_min_(1e-9)
        # The operation wants bytes from 0 up, so zero is moved to the middle.
        middle = self._steps + 1
        rounded = x.mul_(self._steps / largest).add_(middle).round_().to(torch.uint8)
        product: Tensor = torch.ops.onednn.qlinear_pointwise(
            rounded,
            1 / self._steps,
            middle,
            self._weight,
            self._scale,
            self._zeros,
            None,
            1.0,
            0,
            torch.float32,
            "none",
            [],
            "",
        )
        return product.mul_(largest)


class Layer:
    """One layer. ``plain`` and ``matrix`` fetch its weights by name, small ones and large."""

    def __init__(
        self,
        shape: Shape,
        kind: str,
        plain: Callable[[str], Tensor],
        matrix: Callable[[str], Matrix],
    ) -> None:
        self._epsilon = shape.epsilon
        # These norms are stored as their distance from one.
        self._before_attention = 1 + plain("input_layernorm.weight")
        self._before_mlp = 1 + plain("post_attention_layernorm.weight")
        attention: dict[str, type[LinearAttention | FullAttention]] = {
            "linear_attention": LinearAttention,
            "full_attention": FullAttention,
        }
        self._attention = attention[kind](shape, plain, matrix)
        self._gate = matrix("mlp.gate_proj")
        self._up = matrix("mlp.up_proj")
        self._down = matrix("mlp.down_proj")

    def __call__(self, x: Tensor) -> Tensor:
        x = x + self._attention(scaled(x, self._before_attention, self._epsilon))
        h = scaled(x, self._before_mlp, self._epsilon)
        return x + self._down(F.silu(self._gate(h)) * self._up(h))


class LinearAttention:
    """Reads left to right through one small memory per head."""

    def __init__(
        self,
        shape: Shape,
        plain: Callable[[str], Tensor],
        matrix: Callable[[str], Matrix],
    ) -> None:
        self._shape = shape
        self._mix = plain("linear_attn.conv1d.weight").squeeze(1)
        self._to_decay = plain("linear_attn.in_proj_a.weight")
        self._to_gate = plain("linear_attn.in_proj_b.weight")
        self._rate = plain("linear_attn.A_log").exp()
        self._bias = plain("linear_attn.dt_bias")
        self._norm = plain("linear_attn.norm.weight")
        self._inputs = matrix("linear_attn.in_proj_qkv")
        self._output_gate = matrix("linear_attn.in_proj_z")
        self._output = matrix("linear_attn.out_proj")

    def __call__(self, x: Tensor) -> Tensor:
        shape, tokens = self._shape, len(x)
        keys = shape.delta_key_heads * shape.delta_key_size
        query, key, value = self._mixed(self._inputs(x)).split(
            [keys, keys, shape.delta_heads * shape.delta_size], dim=1
        )
        query = self._unit(query) * shape.delta_key_size**-0.5
        key = self._unit(key)
        decay = -self._rate * F.softplus(x @ self._to_decay.T + self._bias)
        gate = torch.sigmoid(x @ self._to_gate.T)
        read = torch.empty(tokens, shape.delta_heads, shape.delta_size)
        delta_rule(
            query.numpy(),
            key.numpy(),
            value.reshape(read.shape).numpy(),
            decay.numpy(),
            gate.numpy(),
            read.numpy(),
        )
        read = scaled(read, self._norm, shape.epsilon).flatten(1)
        return self._output(read * F.silu(self._output_gate(x)))

    def _mixed(self, x: Tensor) -> Tensor:
        """Mix each token with the few before it."""
        mixed = x * self._mix[:, -1]
        for back in range(1, self._mix.shape[1]):
            mixed[back:].addcmul_(x[:-back], self._mix[:, -1 - back])
        return F.silu(mixed)

    def _unit(self, x: Tensor) -> Tensor:
        """Split into heads of length one, each repeated for the memories that share it."""
        shape = self._shape
        x = x.reshape(len(x), shape.delta_key_heads, shape.delta_key_size)
        x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
        return x.repeat_interleave(shape.delta_heads // shape.delta_key_heads, dim=1)


class FullAttention:
    """Every token looks at every token of its text."""

    def __init__(
        self,
        shape: Shape,
        plain: Callable[[str], Tensor],
        matrix: Callable[[str], Matrix],
    ) -> None:
        self._shape = shape
        self._query_norm = 1 + plain("self_attn.q_norm.weight")
        self._key_norm = 1 + plain("self_attn.k_norm.weight")
        self._query = matrix("self_attn.q_proj")
        self._key = matrix("self_attn.k_proj")
        self._value = matrix("self_attn.v_proj")
        self._output = matrix("self_attn.o_proj")
        steps = torch.arange(0, shape.rotated, 2) / shape.rotated
        self._speeds = shape.rotation_base**-steps

    def __call__(self, x: Tensor) -> Tensor:
        shape = self._shape
        query, gate = (
            self._query(x)
            .reshape(len(x), shape.heads, 2 * shape.head_size)
            .chunk(2, dim=-1)
        )
        paired = len(x), shape.paired_heads, shape.head_size
        angles = torch.arange(len(x))[:, None, None] * self._speeds
        query = _rotated(scaled(query, self._query_norm, shape.epsilon), angles)
        key = scaled(self._key(x).reshape(paired), self._key_norm, shape.epsilon)
        key = _rotated(key, angles)
        value = self._value(x).reshape(paired)
        shared = shape.heads // shape.paired_heads
        read = F.scaled_dot_product_attention(
            query.transpose(0, 1),
            key.transpose(0, 1).repeat_interleave(shared, dim=0),
            value.transpose(0, 1).repeat_interleave(shared, dim=0),
        ).transpose(0, 1)
        return self._output((read * torch.sigmoid(gate)).flatten(1))


def _rotated(x: Tensor, angles: Tensor) -> Tensor:
    """Write each token's position into the leading numbers of its heads."""
    half = angles.shape[-1]
    a, b, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    cos, sin = angles.cos(), angles.sin()
    return torch.cat([a * cos - b * sin, b * cos + a * sin, rest], dim=-1)


class Network:
    """The whole model, loaded from an int8 file."""

    def __init__(self, path: Path, threads: int | None) -> None:
        weights = Weights(path)
        shape = Shape.of(weights.about["config"])
        steps = input_steps()

        def matrix(name: str) -> Matrix:
            weight, scale, shrink = (weights[f"{name}.weight_{part}"] for part in "qsc")
            return Int8Matrix(weight, scale, shrink, steps)

        def layer(at: str, kind: str) -> Layer:
            return Layer(
                shape,
                kind,
                lambda name: weights[at + name],
                lambda name: matrix(at + name),
            )

        self._embedding = weights["embed_tokens.weight"]
        self._layers = [
            layer(f"layers.{i}.", kind) for i, kind in enumerate(shape.kinds)
        ]
        self._norm = 1 + weights["norm.weight"]
        self._epsilon = shape.epsilon
        no, yes = weights["readout.weight"]
        self._yes_over_no = yes - no
        self._tokenizer = tokenizer(weights["tokenizer"])

        # Each worker does its own arithmetic, so PyTorch must not split it up further.
        self._workers = ThreadPoolExecutor(
            threads or torch.get_num_threads(),
            initializer=torch.set_num_threads,
            initargs=(1,),
        )

    def margins(self, texts: Sequence[str]) -> list[float]:
        """How much more the model leans to the second answer than to the first."""
        return list(self._workers.map(self._margin, tokenized(self._tokenizer, texts)))

    @torch.inference_mode()
    def _margin(self, tokens: list[int]) -> float:
        x = self._embedding[tokens].float()
        for layer in self._layers:
            x = layer(x)
        return float(scaled(x[-1], self._norm, self._epsilon) @ self._yes_over_no)


def tokenizer(stored: Tensor) -> Tokenizer:
    """The checkpoint's own tokenizer, set to neither cut a text nor fill it up."""
    found = Tokenizer.from_str(stored.numpy().tobytes().decode())
    found.no_padding()
    found.no_truncation()
    return found


def tokenized(tokenizer: Tokenizer, texts: Sequence[str]) -> list[list[int]]:
    found = tokenizer.encode_batch(list(texts), add_special_tokens=False)
    return [text.ids for text in found]
