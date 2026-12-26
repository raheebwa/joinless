# SPDX-License-Identifier: MIT
"""Does the general-purpose model hold up on a benchmark it never saw?

Development measurement, not a published one. The try-it page's model flattens every
record to one text field so that it applies to any two lists (``demo/build_model.py``).
This fits that model on the training pairs of some benchmarks, calibrates it on their
validation pairs, and scores the **validation** pairs of another benchmark that took no
part in fitting (leave one benchmark out):

- in its whole tables, as a customer's two lists would be matched;
- inside small sub-lists drawn around each pair (3-20 records a side, half of them the
  pair's confusable neighbours), as the try-it page matches a pasted sample;
- and the page's own sample lists.

Reported: F1 of the forced label at the thresholds fitted on the *training*
benchmarks (the honest number: nothing about the held-out benchmark is used), the
share answered ``unsure`` and the accuracy of the rest, average precision, and the best
F1 any threshold could reach on the held-out pairs (a diagnostic of ranking alone,
never a result: choosing that threshold reads the held-out labels).

Test files are not read.

    OMP_NUM_THREADS=1 python benchmarks/public/run_transfer.py abt-buy [more held out] \\
        --train amazon-google walmart-amazon wdc-products [--cap 6000] \\
        [--option known_entities=false] [--seed 0] [--out x.json]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from run_small_lists import (
    DEMO_LEFT,
    DEMO_MATCHES,
    DEMO_RIGHT,
    _flatten,
    _read,
    _summary,
    small_lists,
)
from sklearn.metrics import average_precision_score, precision_recall_curve

import joinless
from joinless.engine import FieldSpec, Matcher, Schema

Pair = tuple[str, str, int]

# How records are read: "flat", one text field of every value; "head", the first
# column as a name and every other value as one text field.
REPRESENTATION = "flat"


def shaped(record: dict[str, Any]) -> dict[str, Any]:
    """``record`` as the general model reads it, whatever its columns."""
    if REPRESENTATION == "flat":
        return _flatten(record)
    keys = [k for k in record if k != "id"]
    present = [k for k in keys if record[k] not in (None, "")]
    head = record[keys[0]] if keys and keys[0] in present else None
    rest = " ".join(str(record[k]) for k in present if k != keys[0])
    return {"id": record["id"], "head": head, "rest": rest or None}


def schema() -> Schema:
    if REPRESENTATION == "flat":
        return Schema([FieldSpec("record", kind="text")])
    return Schema([FieldSpec("head", kind="name"), FieldSpec("rest", kind="text")])


def demo(matcher: Matcher) -> list[dict[str, Any]]:
    """The try-it page's sample lists (name, price), every pair close enough."""

    def rows(sample: list[tuple[str, str]]) -> list[dict[str, Any]]:
        out = []
        for i, text in sample:
            name, price = text.rsplit(" ", 1)
            out.append(shaped({"id": i, "name": name, "price": price}))
        return out

    left, right = rows(DEMO_LEFT), rows(DEMO_RIGHT)
    every = [(a, b) for a, _ in DEMO_LEFT for b, _ in DEMO_RIGHT]
    linked = {(s.left_id, s.right_id): s for s in matcher.link(left, right)}
    out = []
    for s in matcher.score_pairs(left, right, every):
        if s.probability < 0.01 and (s.left_id, s.right_id) not in DEMO_MATCHES:
            continue
        kept = linked.get((s.left_id, s.right_id))
        out.append(
            {
                "pair": f"{s.left_id}-{s.right_id}",
                "truth": (s.left_id, s.right_id) in DEMO_MATCHES,
                "p": round(s.probability, 3),
                "answer": s.decision.value,
                "linked": None if kept is None else kept.decision.value,
            }
        )
    return out


def _pairs(path: Path, prefix: str = "") -> list[Pair]:
    return [
        (f"{prefix}{r['left_id']}", f"{prefix}{r['right_id']}", int(r["label"]))
        for r in _read(path)
    ]


def _capped(pairs: list[Pair], cap: int | None, seed: int) -> list[Pair]:
    """At most ``cap`` pairs, drawn keeping the share of matches."""
    if cap is None or len(pairs) <= cap:
        return pairs
    rng = random.Random(seed)
    out: list[Pair] = []
    for label in (0, 1):
        group = [p for p in pairs if p[2] == label]
        out += rng.sample(group, round(cap * len(group) / len(pairs)))
    return out


def training_set(
    data: Path, sources: list[str], cap: int | None, valid_cap: int | None, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Pair], list[Pair]]:
    """The sources' tables, flattened, ids prefixed with the source, and their pairs."""
    left: list[dict[str, Any]] = []
    right: list[dict[str, Any]] = []
    train: list[Pair] = []
    valid: list[Pair] = []
    for bench in sources:
        root = data / bench
        for side, rows in (("left", left), ("right", right)):
            for r in _read(root / f"{side}.jsonl"):
                rows.append({**shaped(r), "id": f"{bench}:{r['id']}"})
        train += _capped(_pairs(root / "train.jsonl", f"{bench}:"), cap, seed)
        valid += _capped(_pairs(root / "valid.jsonl", f"{bench}:"), valid_cap, seed)
    return left, right, train, valid


def _ranking(probabilities: np.ndarray[Any, Any], labels: np.ndarray[Any, Any]) -> Any:
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "best_threshold_f1": float(f1.max()),
    }


def evaluate(
    matcher: Matcher, data: Path, holdout: str, *, seed: int, max_pairs: int | None
) -> dict[str, Any]:
    """One benchmark's validation pairs, whole tables and small lists."""
    started = time.perf_counter()
    root = data / holdout
    left = [shaped(r) for r in _read(root / "left.jsonl")]
    right = [shaped(r) for r in _read(root / "right.jsonl")]
    valid = _pairs(root / "valid.jsonl")
    labels = np.array([y for _, _, y in valid])
    whole = matcher.score_pairs(left, right, valid)
    probabilities = np.array([s.probability for s in whole])
    # The same tables scored by the whole-table classifier, whatever their size.
    kept, matcher.full_context = matcher.full_context, 0
    forced = matcher.score_pairs(left, right, valid)
    matcher.full_context = kept
    forced_p = np.array([s.probability for s in forced])
    pairs = valid
    if max_pairs is not None and len(pairs) > max_pairs:
        pairs = random.Random(seed).sample(pairs, max_pairs)
    short = small_lists(matcher, left, right, pairs, seed)
    short_labels = np.array([y for _, _, y in pairs])
    short_p = np.array([s.probability for s in short])
    return {
        "holdout": holdout,
        # Which classifier scored the whole tables (see Matcher.full_context).
        "whole_regime": "short"
        if matcher.short is not None
        and min(len(left), len(right)) < matcher.full_context
        else "whole",
        "whole": {**_summary(whole, labels), **_ranking(probabilities, labels)},
        "whole_classifier": {
            **_summary(forced, labels),
            **_ranking(forced_p, labels),
        },
        "small": {
            "pairs": len(pairs),
            **_summary(short, short_labels),
            **_ranking(short_p, short_labels),
        },
        "seconds": round(time.perf_counter() - started, 1),
    }


def run(
    data: Path,
    holdouts: list[str],
    sources: list[str],
    *,
    cap: int | None,
    valid_cap: int | None,
    seed: int,
    max_pairs: int | None,
    options: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    left, right, train, valid = training_set(data, sources, cap, valid_cap, seed)
    matcher = Matcher(schema(), random_state=seed, **options)
    matcher.fit(left, right, train, valid)
    fitted = time.perf_counter()
    t = matcher.thresholds
    return {
        "sources": sources,
        "joinless": joinless.__file__,
        "seed": seed,
        "cap": cap,
        "valid_cap": valid_cap,
        "options": options,
        "representation": REPRESENTATION,
        "train_pairs": len(train),
        "valid_pairs": len(valid),
        "known_entities": matcher.uses_known_entities,
        "entity_classifier": matcher.uses_entity_classifier,
        "thresholds": {"low": t.low, "forced": t.forced, "high": t.high},
        "fit_seconds": round(fitted - started, 1),
        "demo": demo(matcher),
        "heldout": [
            {
                "in_domain": holdout in sources,
                **evaluate(matcher, data, holdout, seed=seed, max_pairs=max_pairs),
            }
            for holdout in holdouts
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdouts", nargs="+")
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=Path("/root/jl-data"))
    parser.add_argument("--cap", type=int, help="training pairs kept per source")
    parser.add_argument("--valid-cap", type=int, help="validation pairs per source")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-pairs", type=int, default=1000)
    parser.add_argument(
        "--option",
        action="append",
        default=[],
        help="a Matcher keyword as name=json-value, e.g. known_entities=false",
    )
    parser.add_argument("--representation", choices=("flat", "head"), default="flat")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    global REPRESENTATION
    REPRESENTATION = args.representation
    options = {
        name: json.loads(value)
        for name, value in (o.split("=", 1) for o in args.option)
    }
    result = run(
        args.data,
        args.holdouts,
        args.train,
        cap=args.cap,
        valid_cap=args.valid_cap,
        seed=args.seed,
        max_pairs=args.max_pairs,
        options=options,
    )
    if args.out is not None:
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
