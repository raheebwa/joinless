# SPDX-License-Identifier: MIT
"""Validation F1 of the engine on the public benchmarks prepared under ``/root/jl-data``.

Smoke run, not a published measurement. For each benchmark:

1. the training pairs are split 80/20 at random (seeded); the classifier is fitted on
   the 80% and calibrated, with its thresholds, on the 20%;
2. the official validation pairs are then scored once and never used for fitting, so
   the reported F1 (forced two-way label, ``p >= t``) is an honest held-out figure;
3. blocking recall of :meth:`Matcher.candidates` is measured over the positive training
   and validation pairs.

Test files are not read, and nothing here touches held-out labels.

    python benchmarks/public/run_valid.py [--data /root/jl-data] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

from joinless.engine import Matcher, Schema, blocking_recall

BENCHMARKS = (
    "abt-buy",
    "amazon-google",
    "walmart-amazon",
    "dblp-scholar",
    "wdc-products",
)


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _pairs(rows: list[dict[str, Any]]) -> list[tuple[str, str, int]]:
    return [(r["left_id"], r["right_id"], int(r["label"])) for r in rows]


def _f1(
    predicted: set[tuple[str, str]], truth: set[tuple[str, str]]
) -> dict[str, float]:
    tp = len(predicted & truth)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(truth) if truth else 0.0
    f1 = 2 * tp / (len(predicted) + len(truth)) if predicted or truth else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def run(directory: Path, seed: int = 0) -> dict[str, Any]:
    started = time.perf_counter()
    left, right = _read(directory / "left.jsonl"), _read(directory / "right.jsonl")
    train = _pairs(_read(directory / "train.jsonl"))
    valid = _pairs(_read(directory / "valid.jsonl"))
    shuffled = train[:]
    random.Random(seed).shuffle(shuffled)
    cut = int(0.8 * len(shuffled))
    fit_pairs, calibration_pairs = shuffled[:cut], shuffled[cut:]
    loaded = time.perf_counter()

    schema = Schema.infer(left, right)
    matcher = Matcher(schema).fit(left, right, fit_pairs, calibration_pairs)
    fitted = time.perf_counter()

    scored = matcher.score_pairs(left, right, valid)
    scored_at = time.perf_counter()
    truth = {(lid, rid) for lid, rid, label in valid if label}
    forced = {(str(s.left_id), str(s.right_id)) for s in scored if s.forced_label}
    answered = [s for s in scored if s.decision.value != "unsure"]
    labels = {(lid, rid): label for lid, rid, label in valid}
    correct = len(
        [
            s
            for s in answered
            if (s.decision.value == "match")
            == bool(labels[str(s.left_id), str(s.right_id)])
        ]
    )

    candidates = matcher.candidates(left, right)
    blocked = time.perf_counter()
    positives = [(lid, rid) for lid, rid, label in train + valid if label]
    return {
        "benchmark": directory.name,
        "schema": {f.name: f.kind for f in schema.fields},
        "pairs": {
            "fit": len(fit_pairs),
            "calibration": len(calibration_pairs),
            "valid": len(valid),
        },
        "valid": _f1(forced, truth),
        "three_way": {
            "answered_share": len(answered) / len(scored),
            "answered_accuracy": correct / len(answered) if answered else None,
            "t_lo": matcher.thresholds.low,
            "t_hi": matcher.thresholds.high,
            "t_forced": matcher.thresholds.forced,
        },
        "blocking": {
            "candidates": len(candidates),
            "recall": blocking_recall(candidates, positives),
        },
        "seconds": {
            "load": round(loaded - started, 2),
            "fit": round(fitted - loaded, 2),
            "score_valid": round(scored_at - fitted, 2),
            "blocking": round(blocked - scored_at, 2),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/root/jl-data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only", nargs="*", default=list(BENCHMARKS))
    args = parser.parse_args(argv)
    results = []
    for name in args.only:
        result = run(args.data / name)
        print(json.dumps(result), flush=True)
        results.append(result)
    if args.out:
        record = {
            "python": sys.version.split()[0],
            "machine": platform.machine(),
            "platform": platform.platform(),
            "results": results,
        }
        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
