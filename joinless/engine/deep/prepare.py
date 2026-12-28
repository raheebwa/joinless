# SPDX-License-Identifier: MIT
"""Turn the published checkpoint into the int8 file a :class:`Reader` loads.

    python -m joinless.engine.deep.prepare CHECKPOINT OUTPUT

Nothing here downloads. ``CHECKPOINT`` is a directory holding the files in
:data:`CHECKSUMS`, and a file that is not the one pinned is refused (ADR-0013).

It goes through the model once, one layer at a time: run the layer as published over a few
example prompts, note how large each channel of its inputs gets, round its matrices with that
in mind, write them out, and hand what the layer produced to the next one. No more than one
layer is ever held.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from joinless.engine.deep.network import (
    Layer,
    Matrix,
    Shape,
    tokenized,
    tokenizer,
)
from joinless.engine.deep.prompt import PAPER, PRODUCT, prompt
from joinless.engine.deep.weights import Writer
from joinless.engine.model import UnusableModel
from joinless.engine.types import Row
from joinless.measurement import ArtifactRequirement, verify_artifact

MODEL_ID = "perplexity-ai/pplx-decider-flash-v1.3"
MODEL_REVISION = "3df8d577c17facbdc995536bfb65785f1582a1e6"
MODEL_LICENSE = "apache-2.0"

CHECKSUMS = {
    "config.json": "1bdb718faa99e32673f1622ea2f536affe20867bcb4703888aac9a030ec59e22",
    "tokenizer.json": "a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f",
    "readout.safetensors": "46358a2e2639f1956561687ba261dd9b37506f878e90eb5eabc15f114532bec3",
    "model-00001-of-00002.safetensors": "0048d1ddf2c5754fc05540fccdbc4ac50407e5cf14a35326be01cac0756b4de6",
    "model-00002-of-00002.safetensors": "40e0c0ccb3248a59db0724ffd1ad1c81fc935d9f474e6fd52e9df32af4690608",
}

DOWNLOAD = (
    f"hf download {MODEL_ID} --revision {MODEL_REVISION} --local-dir CHECKPOINT "
    + " ".join(CHECKSUMS)
)

# Invented records (ADR-0004), as varied as the lists people link: what matters is only that
# they make each channel about as large as real records do.
_EXAMPLES = [
    (PRODUCT, left, right)
    for left, right in (
        (
            {
                "title": "quillon kq-4410 stainless steel kettle 1.7 l",
                "brand": "quillon",
                "modelno": "kq4410",
                "price": "39.99",
            },
            {
                "title": "Quillon Kettle, 1.7 Litre, Brushed Steel (KQ-4410B)",
                "category": "kitchen appliances",
                "price": "42.5",
            },
        ),
        (
            {
                "name": "Tanbrook TB-220 Cordless Drill 18V - 2 Batteries, Charger & Case",
                "description": "Tanbrook 18V cordless drill, 2-speed gearbox, 13mm keyless "
                "chuck, 60Nm torque, LED work light, supplied with two 2.0Ah Li-Ion batteries",
                "price": "129.00",
                "priceCurrency": "GBP",
            },
            {
                "name": "Tanbrook TB-240 18V Combi Drill (Body Only)",
                "description": "Bare unit. Brushless motor, 85Nm, no battery or charger",
                "price": "99.95",
                "priceCurrency": "GBP",
            },
        ),
        (
            {
                "title": "Orvane Stride 7 Laufschuh Herren schwarz/weiß Gr. 43",
                "brand": "Orvane",
            },
            {
                "title": "ORVANE Stride 7 men's running shoe black white EU 43 US 9.5",
                "brand": "Orvane Sports",
                "description": "Lightweight mesh upper, 8 mm drop, rubber outsole",
            },
        ),
        (
            {
                "title": "melvory photo studio 5 deluxe upgrade (win/mac)",
                "manufacturer": "melvory software",
                "price": "59.99",
            },
            {
                "title": "melvory photo studio 5 deluxe - full version pc dvd",
                "price": "109.0",
            },
        ),
        (
            {
                "title": "Zentriq 2TB NVMe M.2 2280 PCIe 4.0 x4 SSD ZQ980-2T0 7000MB/s",
                "brand": "Zentriq",
                "description": "Internal solid state drive, 3D TLC, heatsink, 5 year warranty",
            },
            {
                "title": "SSD Zentriq ZQ980 1 TB M.2 NVMe",
                "price": "89,90",
                "priceCurrency": "EUR",
            },
        ),
        (
            {
                "title": "Harlune Ultra Black Ink Cartridge HL-33XL (2-pack)",
                "category": "printers - ink",
                "modelno": "hl33xl2",
            },
            {
                "title": "harlune hl-33 black ink cartridge original",
                "modelno": "hl33bk",
                "price": "17.88",
            },
        ),
        (
            {
                "name": "Verrane GmbH & Co. KG",
                "address": "12 Example Street",
                "city": "Sampletown",
                "phone": "+000 000 000 000",
            },
            {
                "name": "Verrane Holding",
                "address": "Example St. 12, 1st floor",
                "city": "Sampletown",
            },
        ),
        (
            {"name": "Zorvane Quillmarrow", "born": "1960-04-02", "country": "FR"},
            {"name": "QUILLMARROW, Zorvane A.", "born": "2 Apr 1960"},
        ),
    )
] + [
    (PAPER, left, right)
    for left, right in (
        (
            {
                "title": "Adaptive join ordering for skewed streams",
                "authors": "Q. Marrowind, T. Zelvane, P. Ostrick",
                "venue": "Proc. Example Conf. on Data Systems",
                "year": "2003",
            },
            {
                "title": "Adaptive Join Ordering for Skewed Streams (extended abstract)",
                "authors": "Marrowind Q, Zelvane T",
                "venue": "Example Journal of Data Management 12(4): 301-329",
                "year": "2005",
            },
        ),
        (
            {
                "title": "a note on indexing moving objects",
                "authors": "l ostrick",
                "venue": "sample letters",
                "year": "1999",
            },
            {
                "title": "Indexing Moving Objects: A Survey of Methods and Open Problems",
                "authors": "Lenn Ostrick, Mara Tivolane, et al.",
            },
        ),
    )
]


def prepare(checkpoint: Path, output: Path) -> None:
    """Write ``output`` from the files in ``checkpoint``, after checking that they are whole."""
    for name, digest in CHECKSUMS.items():
        reason = verify_artifact(ArtifactRequirement(checkpoint / name, digest))
        if reason is not None:
            raise UnusableModel(f"{reason}. Get the files with `{DOWNLOAD}`")
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    about = {
        "source": f"{MODEL_ID}@{MODEL_REVISION}",
        "license": MODEL_LICENSE,
        "config": config["text_config"],
    }
    with torch.inference_mode(), Writer(output, about) as out:
        _convert(checkpoint, Shape.of(config["text_config"]), out)


def _convert(checkpoint: Path, shape: Shape, out: Writer) -> None:
    published = _Published(checkpoint)
    words = torch.frombuffer(
        bytearray((checkpoint / "tokenizer.json").read_bytes()), dtype=torch.uint8
    )
    texts = tokenized(
        tokenizer(words),
        [
            prompt(Row("a", left), Row("b", right), question)
            for question, left, right in _EXAMPLES
        ],
    )

    readout = safe_open(checkpoint / "readout.safetensors", "pt").get_tensor("weight")
    out.add("readout.weight", readout[:2].float())  # the codes A and B
    out.add("norm.weight", published["norm.weight"].float())
    embedding = published["embed_tokens.weight"]
    out.add("embed_tokens.weight", embedding)
    states = [embedding[text].float() for text in texts]
    for i, kind in enumerate(shape.kinds):
        states = _convert_layer(f"layers.{i}.", kind, shape, published, out, states)
    out.add("tokenizer", words)


def _convert_layer(
    at: str,
    kind: str,
    shape: Shape,
    published: _Published,
    out: Writer,
    states: list[Tensor],
) -> list[Tensor]:
    """Write one layer, and return what it makes of the example prompts."""
    observed: dict[str, _Observed] = {}

    def plain(name: str) -> Tensor:
        weight = published[at + name].float()
        out.add(at + name, weight)
        return weight

    def matrix(name: str) -> Matrix:
        observed[name] = _Observed(published[f"{at}{name}.weight"].float())
        return observed[name]

    layer = Layer(shape, kind, plain, matrix)
    states = [layer(x) for x in states]
    rounded = {name: _rounded(seen) for name, seen in observed.items()}
    for name, (_, scale, shrink) in rounded.items():
        out.add(f"{at}{name}.weight_s", scale)
        out.add(f"{at}{name}.weight_c", shrink)
    for name, (weight, _, _) in rounded.items():
        out.add(f"{at}{name}.weight_q", weight)
    return states


class _Published:
    """The checkpoint's language model, spread over several files. Its other half sees images."""

    def __init__(self, checkpoint: Path) -> None:
        self._files = {
            name: file
            for shard in sorted(checkpoint.glob("model-*.safetensors"))
            for file in [safe_open(shard, "pt")]
            for name in file.keys()  # noqa: SIM118 - the file is not a mapping
        }

    def __getitem__(self, name: str) -> Tensor:
        name = f"language_model.{name}"
        tensor: Tensor = self._files[name].get_tensor(name)
        return tensor


class _Observed:
    """A matrix as published, that remembers how large each channel of its input got."""

    def __init__(self, weight: Tensor) -> None:
        self.weight = weight
        self.largest = torch.zeros(weight.shape[1])

    def __call__(self, x: Tensor) -> Tensor:
        self.largest = torch.maximum(self.largest, x.abs().amax(0))
        return x @ self.weight.T


def _rounded(seen: _Observed) -> tuple[Tensor, Tensor, Tensor]:
    """The matrix in bytes, the scale of each row, and what to shrink each input channel by.

    Dividing a channel by its full size would move the loss of precision from the inputs to
    the weights; the power shares it between them.
    """
    largest = seen.largest.clamp_min(1e-4)
    stretch = (largest / largest.median()).pow(0.75).clamp(0.05, 1e4)
    weight = seen.weight * stretch
    scale = weight.abs().amax(1).clamp_min(1e-9) / 127
    return (weight / scale[:, None]).round().to(torch.int8), scale, 1 / stretch


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m joinless.engine.deep.prepare",
        description="Make the int8 file from the published checkpoint.",
        epilog=f"Get the checkpoint first: {DOWNLOAD}",
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        prepare(args.checkpoint, args.output)
    except UnusableModel as error:
        parser.error(str(error))
    print(f"{args.output}: {args.output.stat().st_size / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
