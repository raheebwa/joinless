# SPDX-License-Identifier: MIT
"""The int8 reader, checked on a tiny checkpoint with random weights against plain floats."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from joinless.engine.deep import PAPER, PRODUCT, Reader, network, prepare
from joinless.engine.deep.kernels import delta_rule
from joinless.engine.deep.prompt import prompt
from joinless.engine.deep.weights import Writer
from joinless.engine.model import UnusableModel
from joinless.engine.types import Row

Floats = NDArray[np.float64]
Pair = tuple[Row, Row]

HIDDEN, INNER = 32, 48
CONFIG: dict[str, Any] = {
    "layer_types": ["linear_attention", "full_attention", "linear_attention"],
    "rms_norm_eps": 1e-6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000},
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 12,
}
WORDS = ["Quillon", "kettle", "lamp", "Tanbrook", "steel", "100", "200", "mini", "blue"]


def tiny_weights() -> dict[str, torch.Tensor]:
    torch.manual_seed(5)

    def matrix(rows: int, columns: int) -> torch.Tensor:
        return torch.randn(rows, columns) / columns**0.5

    weights = {
        "embed_tokens.weight": torch.randn(300, HIDDEN),
        "norm.weight": torch.randn(HIDDEN) / 5,
    }
    # A few channels far larger than the rest, as in the real model.
    weights["embed_tokens.weight"][:, :2] *= 50
    for i, kind in enumerate(CONFIG["layer_types"]):
        layer = {
            "input_layernorm.weight": torch.randn(HIDDEN) / 5,
            "post_attention_layernorm.weight": torch.randn(HIDDEN) / 5,
            "mlp.gate_proj.weight": matrix(INNER, HIDDEN),
            "mlp.up_proj.weight": matrix(INNER, HIDDEN),
            "mlp.down_proj.weight": matrix(HIDDEN, INNER),
        }
        if kind == "full_attention":
            layer |= {
                "self_attn.q_proj.weight": matrix(2 * 4 * 8, HIDDEN),
                "self_attn.k_proj.weight": matrix(2 * 8, HIDDEN),
                "self_attn.v_proj.weight": matrix(2 * 8, HIDDEN),
                "self_attn.o_proj.weight": matrix(HIDDEN, 4 * 8),
                "self_attn.q_norm.weight": torch.randn(8) / 5,
                "self_attn.k_norm.weight": torch.randn(8) / 5,
            }
        else:
            layer |= {
                "linear_attn.in_proj_qkv.weight": matrix(2 * 2 * 8 + 4 * 12, HIDDEN),
                "linear_attn.in_proj_z.weight": matrix(4 * 12, HIDDEN),
                "linear_attn.out_proj.weight": matrix(HIDDEN, 4 * 12),
                "linear_attn.in_proj_a.weight": matrix(4, HIDDEN),
                "linear_attn.in_proj_b.weight": matrix(4, HIDDEN),
                "linear_attn.conv1d.weight": torch.randn(2 * 2 * 8 + 4 * 12, 1, 4) / 2,
                "linear_attn.A_log": torch.randn(4) - 3,
                "linear_attn.dt_bias": torch.randn(4),
                "linear_attn.norm.weight": 1 + torch.randn(12) / 5,
            }
        weights |= {f"layers.{i}.{name}": weight for name, weight in layer.items()}
    return {name: weight.to(torch.bfloat16) for name, weight in weights.items()}


def tiny_tokenizer() -> Tokenizer:
    """One token per byte, but for the fixed parts of the prompt, to keep texts short."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    found = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    found.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    found.decoder = decoders.ByteLevel()
    fixed = prompt(Row("a", {}), Row("b", {}), PRODUCT)
    before, after = fixed.split("Product A: \nProduct B: ")
    found.add_special_tokens([before, after, "<|fim_middle|>", "<|fim_suffix|>"])
    # Published tokenizers may be set to cut and fill up texts; a reader must do neither.
    found.enable_truncation(4)
    found.enable_padding(length=64)
    return found


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("checkpoint")
    weights = {f"language_model.{k}": v for k, v in tiny_weights().items()}
    weights["visual.patch.weight"] = torch.ones(2, 2)
    names = sorted(weights)
    for shard, part in enumerate((names[::2], names[1::2]), start=1):
        save_file(
            {name: weights[name] for name in part},
            directory / f"model-0000{shard}-of-00002.safetensors",
        )
    torch.manual_seed(6)
    save_file(
        {"weight": torch.randn(5, HIDDEN).to(torch.bfloat16)},
        directory / "readout.safetensors",
    )
    (directory / "config.json").write_text(json.dumps({"text_config": CONFIG}))
    tiny_tokenizer().save(str(directory / "tokenizer.json"))
    return directory


def digests(checkpoint: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
        for name in prepare.CHECKSUMS
    }


@pytest.fixture(scope="module", autouse=True)
def pinned(checkpoint: Path) -> Iterator[None]:
    """Pin the tiny checkpoint's files in place of the published ones."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prepare, "CHECKSUMS", digests(checkpoint))
        yield


@pytest.fixture(scope="module")
def int8_file(
    pinned: None, checkpoint: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    path = tmp_path_factory.mktemp("int8") / "tiny.safetensors"
    prepare.prepare(checkpoint, path)
    return path


@pytest.fixture(scope="module")
def reader(int8_file: Path) -> Reader:
    return Reader(int8_file)


def some_pairs(count: int) -> list[Pair]:
    rng = np.random.default_rng(1)

    def row(key: str) -> Row:
        words = rng.choice(WORDS, size=rng.integers(1, 9))
        return Row(key, {"name": " ".join(words), "price": str(rng.integers(1, 99))})

    return [(row(f"a{i}"), row(f"b{i}")) for i in range(count)]


def rms(x: Floats, weight: Floats) -> Floats:
    return np.asarray(x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6) * weight)


def sigmoid(x: Floats) -> Floats:
    return np.asarray(1 / (1 + np.exp(-x)))


def silu(x: Floats) -> Floats:
    return x * sigmoid(x)


class Plain:
    """The published model by the book: doubles, one text, one token and head at a time."""

    def __init__(self, checkpoint: Path) -> None:
        self.w = {k: v.double().numpy() for k, v in tiny_weights().items()}
        torch.manual_seed(6)
        self.readout = torch.randn(5, HIDDEN).to(torch.bfloat16).double().numpy()
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

    def margin(self, pair: Pair) -> float:
        text = prompt(*pair, PRODUCT)
        x = self.w["embed_tokens.weight"][self.tokenizer.encode(text).ids]
        for i, kind in enumerate(CONFIG["layer_types"]):
            w = {
                k.removeprefix(f"layers.{i}."): v
                for k, v in self.w.items()
                if k.startswith(f"layers.{i}.")
            }
            h = rms(x, 1 + w["input_layernorm.weight"])
            x = x + (self.full if kind == "full_attention" else self.linear)(w, h)
            h = rms(x, 1 + w["post_attention_layernorm.weight"])
            gate, up = h @ w["mlp.gate_proj.weight"].T, h @ w["mlp.up_proj.weight"].T
            x = x + (silu(gate) * up) @ w["mlp.down_proj.weight"].T
        no, yes, *_ = self.readout @ rms(x[-1], 1 + self.w["norm.weight"])
        return float(yes - no)

    @staticmethod
    def linear(w: dict[str, Floats], x: Floats) -> Floats:
        raw = x @ w["linear_attn.in_proj_qkv.weight"].T
        padded = np.vstack([np.zeros((3, raw.shape[1])), raw])
        mix = w["linear_attn.conv1d.weight"][:, 0]
        mixed = silu(
            np.array([(padded[t : t + 4].T * mix).sum(1) for t in range(len(x))])
        )
        out = np.zeros((len(x), 4, 12))
        for head in range(4):
            shared = head // 2 * 8
            memory = np.zeros((8, 12))
            for t in range(len(x)):
                q, k = mixed[t, shared:][:8], mixed[t, 16 + shared :][:8]
                q = q / np.sqrt(q @ q + 1e-6) / 8**0.5
                k = k / np.sqrt(k @ k + 1e-6)
                v = mixed[t, 32 + 12 * head :][:12]
                a = x[t] @ w["linear_attn.in_proj_a.weight"][head]
                fade = np.logaddexp(0, a + w["linear_attn.dt_bias"][head])
                memory *= np.exp(-np.exp(w["linear_attn.A_log"][head]) * fade)
                gate = sigmoid(x[t] @ w["linear_attn.in_proj_b.weight"][head])
                memory += np.outer(k, gate * (v - k @ memory))
                out[t, head] = q @ memory
        read = rms(out, w["linear_attn.norm.weight"]).reshape(len(x), -1)
        gate = silu(x @ w["linear_attn.in_proj_z.weight"].T)
        return np.asarray((read * gate) @ w["linear_attn.out_proj.weight"].T)

    @staticmethod
    def full(w: dict[str, Floats], x: Floats) -> Floats:
        def turned(h: Floats) -> Floats:
            pairs = h[..., :2] + 1j * h[..., 2:4]
            pairs = pairs * np.exp(1j * np.arange(len(x))[:, None] / [1, 100])
            return np.concatenate([pairs.real, pairs.imag, h[..., 4:]], -1)

        asked = (x @ w["self_attn.q_proj.weight"].T).reshape(len(x), 4, 16)
        keys = (x @ w["self_attn.k_proj.weight"].T).reshape(len(x), 2, 8)
        values = (x @ w["self_attn.v_proj.weight"].T).reshape(len(x), 2, 8)
        out = np.zeros((len(x), 4, 8))
        for head in range(4):
            q = turned(rms(asked[:, head, :8], 1 + w["self_attn.q_norm.weight"]))
            k = turned(rms(keys[:, head // 2], 1 + w["self_attn.k_norm.weight"]))
            share = np.exp(q @ k.T / 8**0.5)
            share /= share.sum(1, keepdims=True)
            out[:, head] = share @ values[:, head // 2] * sigmoid(asked[:, head, 8:])
        return np.asarray(out.reshape(len(x), -1) @ w["self_attn.o_proj.weight"].T)


def test_margins_are_those_of_the_published_weights(
    reader: Reader, checkpoint: Path
) -> None:
    pairs = some_pairs(24)
    expected = np.array([Plain(checkpoint).margin(pair) for pair in pairs])
    difference = np.abs(np.array(reader.margins(pairs)) - expected)
    assert difference.mean() < 0.1 * expected.std()


def test_a_pair_scores_the_same_alone_and_among_others(reader: Reader) -> None:
    pairs = some_pairs(24)
    alone = [reader.margins([pair])[0] for pair in pairs]
    assert reader.margins(pairs) == pytest.approx(alone, abs=1e-3)
    assert reader.margins(pairs[::-1]) == pytest.approx(alone[::-1], abs=1e-3)
    assert len(set(np.round(alone, 2))) > 12  # so a wrong order could not pass


def test_long_and_very_short_records_are_read_whole(
    reader: Reader, checkpoint: Path
) -> None:
    many = {f"field {i}": "Quillon steel kettle" for i in range(50)}
    pairs = [(Row("a", many), Row("b", {"name": "lamp"})), (Row("a", {}), Row("b", {}))]
    expected = [Plain(checkpoint).margin(pair) for pair in pairs]
    assert reader.margins(pairs) == pytest.approx(expected, abs=0.2)


def test_no_pairs_have_no_margins(reader: Reader) -> None:
    assert reader.margins([]) == []


def test_the_question_changes_the_margin(reader: Reader) -> None:
    pairs = some_pairs(1)
    asked = reader.margins(pairs, question=PAPER)
    assert asked != pytest.approx(reader.margins(pairs), abs=1e-3)


def test_the_number_of_threads_changes_nothing_but_the_speed(
    int8_file: Path, reader: Reader
) -> None:
    pairs, before = some_pairs(6), torch.get_num_threads()
    for threads in (1, 3):
        margins = Reader(str(int8_file), threads=threads).margins(pairs)
        assert margins == pytest.approx(reader.margins(pairs), abs=1e-3)
    assert (
        torch.get_num_threads() == before
    )  # the caller's own PyTorch work is unaffected


def in_a_new_process(code: str, *args: str, **env: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", code, *args],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_an_older_processor_gives_the_same_answer(
    int8_file: Path, reader: Reader
) -> None:
    """Without VNNI instructions, byte products overflow unless the inputs are kept small."""
    pairs = some_pairs(8)
    code = """
import json, sys
from joinless.engine.deep import Reader, network
from joinless.engine.types import Row
pairs = [(Row("a", a), Row("b", b)) for a, b in json.loads(sys.argv[2])]
print(json.dumps([network.input_steps(), Reader(sys.argv[1]).margins(pairs)]))
"""
    sent = json.dumps([[dict(a.fields), dict(b.fields)] for a, b in pairs])
    said = in_a_new_process(code, str(int8_file), sent, ONEDNN_MAX_CPU_ISA="AVX2")
    steps, margins = json.loads(said)
    assert steps == 63
    assert margins == pytest.approx(reader.margins(pairs), abs=0.2)


def test_input_steps_fill_the_byte_unless_that_overflows() -> None:
    assert network.input_steps() in (63, 127)


def test_the_kernel_computes_what_its_source_says() -> None:
    """Coverage and debuggers see the Python; users run what numba made of it."""
    rng = np.random.default_rng(0)

    def random(*shape: int) -> NDArray[np.float32]:
        return rng.normal(size=shape).astype(np.float32)

    query, key, value = random(7, 2, 4), random(7, 2, 4), random(7, 2, 6)
    inputs = query, key, value, -abs(random(7, 2)), random(7, 2)
    compiled, interpreted = np.empty_like(value), np.empty_like(value)
    delta_rule(*inputs, compiled)
    delta_rule.py_func(*inputs, interpreted)
    np.testing.assert_allclose(compiled, interpreted, rtol=1e-4, atol=1e-5)


def test_two_threads_can_ask_one_reader_at_once(reader: Reader) -> None:
    pairs = some_pairs(12)
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(reader.margins, (pairs, pairs[::-1]))
    assert first == pytest.approx(second[::-1], abs=1e-3)
    assert first == pytest.approx(reader.margins(pairs), abs=1e-3)


def test_nothing_heavy_is_loaded_until_a_reader_is_made() -> None:
    code = "import sys, joinless.engine.deep; print(*sys.modules)"
    loaded = {name.split(".")[0] for name in in_a_new_process(code).split()}
    assert not loaded & {"torch", "numba", "tokenizers", "safetensors", "numpy"}


def test_without_the_extra_the_error_says_what_to_install(
    int8_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "joinless.engine.deep.network")
    monkeypatch.delattr("joinless.engine.deep.network")
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match=r"needs torch.*joinless\[deep\]"):
        Reader(int8_file)


def test_a_missing_file_names_the_command_that_makes_it(tmp_path: Path) -> None:
    with pytest.raises(UnusableModel, match=r"no model at .*deep\.prepare"):
        Reader(tmp_path / "absent")


def flipped(path: Path, at: int) -> bytes:
    content = bytearray(path.read_bytes())
    content[at] ^= 1
    return bytes(content)


@pytest.mark.parametrize("part", ["weight", "description", "header", "end", "all"])
def test_a_damaged_file_is_refused(part: str, int8_file: Path, tmp_path: Path) -> None:
    content = int8_file.read_bytes()
    damaged = {
        "weight": flipped(int8_file, len(content) // 2 + (8 + (1 << 20)) // 2),
        "description": flipped(int8_file, content.index(b"apache-2.0")),
        "header": flipped(int8_file, 8),
        "end": content[:-100],
        "all": b"",
    }[part]
    (tmp_path / "damaged").write_bytes(damaged)
    with pytest.raises(UnusableModel, match=r"damaged.*make it again"):
        Reader(tmp_path / "damaged")


def test_a_safetensors_file_of_another_kind_is_refused(checkpoint: Path) -> None:
    with pytest.raises(UnusableModel, match="not a model of this kind"):
        Reader(checkpoint / "readout.safetensors")


def test_a_file_without_all_its_weights_is_refused(tmp_path: Path) -> None:
    with Writer(tmp_path / "partial", {"config": CONFIG}) as out:
        out.add("norm.weight", torch.ones(HIDDEN))
    with pytest.raises(UnusableModel, match=r"embed_tokens.*make it again"):
        Reader(tmp_path / "partial")


def test_a_file_of_another_version_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("joinless.engine.deep.weights.SCHEMA", "joinless/deep@0")
    with Writer(tmp_path / "old", {}):
        pass
    monkeypatch.undo()
    with pytest.raises(UnusableModel, match="found 'joinless/deep@0'"):
        Reader(tmp_path / "old")


@pytest.mark.parametrize("name", ["config.json", "model-00002-of-00002.safetensors"])
def test_a_checkpoint_other_than_the_pinned_one_is_refused(
    name: str, checkpoint: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(checkpoint, copy)
    (copy / name).write_bytes(flipped(copy / name, -1))
    with pytest.raises(UnusableModel, match=rf"checksum mismatch.*{name}.*hf download"):
        prepare.prepare(copy, tmp_path / "out")
    (copy / name).unlink()
    with pytest.raises(UnusableModel, match=rf"missing at .*{name}.*hf download"):
        prepare.prepare(copy, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_conversion_that_fails_leaves_nothing_behind(
    checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy, out = tmp_path / "copy", tmp_path / "out"
    shutil.copytree(checkpoint, copy)
    out.mkdir()
    longer = {**CONFIG, "layer_types": CONFIG["layer_types"] + ["full_attention"]}
    (copy / "config.json").write_text(json.dumps({"text_config": longer}))
    monkeypatch.setattr(prepare, "CHECKSUMS", digests(copy))
    with pytest.raises(KeyError, match=r"layers\.3"):
        prepare.prepare(copy, out / "int8")
    assert not list(out.iterdir())


def test_the_command_writes_the_same_file(
    checkpoint: Path,
    int8_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    assert prepare.main([str(checkpoint), str(out)]) == 0
    assert out.read_bytes() == int8_file.read_bytes()
    assert "0.00 GB" in capsys.readouterr().out


def test_the_command_says_why_it_cannot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        prepare.main([str(tmp_path), str(tmp_path / "out")])
    assert stopped.value.code == 2
    assert "artifact missing" in capsys.readouterr().err
