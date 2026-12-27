# SPDX-License-Identifier: MIT
"""Write test predictions for one benchmark, for the separate scorer to judge.

The classifier is fitted on the official training pairs; calibration and the three
decision thresholds are fitted on the official validation pairs. Test pairs are read
without labels (``/root/jl-data/<bench>/test.jsonl`` holds none) and scored once.
Scoring happens elsewhere: ``python -m scorer submit <bench> <out>`` compares the file
with the held-out labels and records the look in ``benchmarks/vault-ledger.jsonl``.

    python benchmarks/public/predict_test.py <bench> <out.jsonl> [--data /root/jl-data]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from joinless.engine import Matcher, Schema


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bench")
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("/root/jl-data"))
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="never use what the training labels say about entities: neither the "
        "memory of known entities nor the classifier of records into them",
    )
    parser.add_argument(
        "--judge",
        type=Path,
        help="a pinned local GGUF model to settle pairs in the unsure band "
        "(joinless.engine.arbiter); kept only if it wins on validation",
    )
    parser.add_argument(
        "--shots",
        type=Path,
        help="JSON lines of TRAINING pairs {left_id, right_id, label} shown to the judge",
    )
    parser.add_argument("--noun", default="product")
    args = parser.parse_args()
    root = args.data / args.bench
    left, right = _read(root / "left.jsonl"), _read(root / "right.jsonl")

    def pairs(name: str) -> list[tuple[str, str, int]]:
        return [
            (r["left_id"], r["right_id"], int(r["label"])) for r in _read(root / name)
        ]

    forget = False if args.no_memory else None
    matcher = Matcher(
        Schema.infer(left, right), known_entities=forget, entity_classifier=forget
    )
    matcher.fit(left, right, pairs("train.jsonl"), pairs("valid.jsonl"))
    test = _read(root / "test.jsonl")
    scored = matcher.score_pairs(
        left, right, [(r["left_id"], r["right_id"]) for r in test]
    )
    with args.out.open("w", encoding="utf-8") as handle:
        for row, s in zip(test, scored, strict=True):
            line = {
                "pair_id": row["pair_id"],
                "label": int(s.forced_label),
                "decision": s.decision.value,
                "probability": float(s.probability),
            }
            handle.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
