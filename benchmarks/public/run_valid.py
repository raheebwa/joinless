# SPDX-License-Identifier: MIT
"""Validation F1 of the engine on the public benchmarks prepared under ``/root/jl-data``.

Smoke run, not a published measurement. For each benchmark:

1. the classifier is fitted on all the official training pairs and calibrated, with its
   thresholds, on the official validation pairs: that is what the validation split is
   for, and it matters where training and validation differ in match rate (WDC
   Products: 43% against 11%);
2. ``valid`` is the F1 of the forced two-way label on validation with the threshold
   fitted on those same pairs: optimistic, an in-sample threshold;
3. ``valid_crossfit`` is the honest development figure: the classifier's uncalibrated
   validation scores are cut into 5 stratified folds, and each fold is labelled by an
   isotonic calibration and forced threshold fitted on the other four;
4. blocking recall of :meth:`Matcher.candidates` is measured over the positive training
   and validation pairs.

Test files are not read, and nothing here touches held-out labels.

    OMP_NUM_THREADS=1 python benchmarks/public/run_valid.py [--data /root/jl-data] \
        [--out results.json] [--only abt-buy ...] [--seeds 0 1 2] [--no-blocking]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

from joinless.engine import Matcher, Schema, blocking_recall
from joinless.engine.thresholds import Thresholds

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


class _Uncalibrated:
    """Stands in for the fitted isotonic map, to read the classifier's own scores."""

    def predict(self, scores: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return scores


def _crossfit_f1(
    raw: np.ndarray[Any, Any], labels: np.ndarray[Any, Any], seed: int
) -> float:
    predicted = np.zeros(len(labels), dtype=bool)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    for fit, held in folds.split(raw, labels):
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        calibrator.fit(raw[fit], labels[fit])
        cut = Thresholds.fit(calibrator.predict(raw[fit]), labels[fit]).forced
        predicted[held] = calibrator.predict(raw[held]) >= cut
    tp = int((predicted & (labels == 1)).sum())
    return 2 * tp / (int(predicted.sum()) + int(labels.sum()))


def run(directory: Path, seed: int = 0, blocking: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    left, right = _read(directory / "left.jsonl"), _read(directory / "right.jsonl")
    train = _pairs(_read(directory / "train.jsonl"))
    valid = _pairs(_read(directory / "valid.jsonl"))
    loaded = time.perf_counter()

    schema = Schema.infer(left, right)
    matcher = Matcher(schema, random_state=seed).fit(left, right, train, valid)
    fitted = time.perf_counter()

    scored = matcher.score_pairs(left, right, valid)
    calibrator, matcher.calibrator = matcher.calibrator, _Uncalibrated()  # type: ignore[assignment]
    raw = np.array([s.probability for s in matcher.score_pairs(left, right, valid)])
    matcher.calibrator = calibrator
    crossfit = _crossfit_f1(raw, np.array([label for _, _, label in valid]), seed)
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

    positives = [(lid, rid) for lid, rid, label in train + valid if label]
    candidates = matcher.candidates(left, right) if blocking else []
    blocked = time.perf_counter()
    return {
        "benchmark": directory.name,
        "schema": {f.name: f.kind for f in schema.fields},
        "pairs": {"train": len(train), "valid": len(valid)},
        "known_entities": {
            "used": matcher.uses_known_entities,
            "entity_classifier_used": matcher.uses_entity_classifier,
            "valid_average_precision": matcher.selection,
            "win_shares": matcher.win_shares,
        },
        "valid": _f1(forced, truth),
        "valid_crossfit": {"f1": crossfit},
        "three_way": {
            "answered_share": len(answered) / len(scored),
            "answered_accuracy": correct / len(answered) if answered else None,
            "t_lo": matcher.thresholds.low,
            "t_hi": matcher.thresholds.high,
            "t_forced": matcher.thresholds.forced,
        },
        "blocking": {
            "candidates": len(candidates),
            "recall": blocking_recall(candidates, positives) if blocking else None,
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
    parser.add_argument("--no-blocking", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    args = parser.parse_args(argv)
    results = []
    for name in args.only:
        for seed in args.seeds:
            result = run(args.data / name, seed=seed, blocking=not args.no_blocking)
            result["seed"] = seed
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
