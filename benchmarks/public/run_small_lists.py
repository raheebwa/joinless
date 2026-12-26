# SPDX-License-Identifier: MIT
"""Does a pair's answer depend on how many other records happen to be in the lists?

Development measurement, not a published one. For one benchmark under ``/root/jl-data``:

1. a matcher is fitted as :mod:`benchmarks.public.run_valid` fits it (or, with
   ``--flatten``, on records flattened to one text field, the way the try-it page's model
   is built by ``demo/build_model.py``);
2. every validation pair is scored in the full tables (``p_full``);
3. every validation pair is scored again inside a small sub-list of its own: its two
   records plus 2 to 19 others per side, half of them drawn from the records blocking
   proposes next to the pair (the confusable ones) and half at random (``p_small``);
4. reported: the mean absolute difference ``|p_small - p_full|``, the F1 of the forced
   label in each context, and the share of pairs whose three-way answer changes.

The demo's own sample lists are scored too, every pair of them, with ``--demo``.

Test files are not read.

    OMP_NUM_THREADS=1 python benchmarks/public/run_small_lists.py abt-buy --flatten \
        [--data /root/jl-data] [--seed 0] [--max-pairs 2000] [--demo] [--out x.json]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from run_valid import _crossfit_f1, _Uncalibrated

import joinless
from joinless.engine import FieldSpec, Matcher, Schema, ScoredPair

Record = dict[str, Any]

DEMO_LEFT = [
    ("a1", "Canon PowerShot SD1100 IS 8MP Digital Camera Blue 199.99"),
    ("a2", "Sony Cyber-shot DSC-W120 7.2MP Camera Black 179.00"),
    ("a3", "Samsung 46in LN46A650 1080p LCD HDTV 1499.00"),
    ("a4", "Logitech MX Revolution Cordless Laser Mouse 99.99"),
    ("a5", "Apple iPod nano 8GB Silver 4th Generation 149.00"),
]
DEMO_RIGHT = [
    ("b1", "Sony DSC-W120 Cyber-shot 7.2 Megapixel Digital Camera (Black) 169.95"),
    ("b2", "Canon PowerShot SD1100IS Blue 8.0 MP 189.00"),
    ("b3", "Apple iPod nano 16GB Silver (4th gen) 199.00"),
    ("b4", "Logitech MX Revolution mouse 89.50"),
    ("b5", "Samsung LN52A650 52 inch LCD TV 1080p 2199.00"),
    ("b6", "Sony DSC-W130 Cyber-shot 8.1MP Camera Black 199.95"),
]
DEMO_MATCHES = {("a1", "b2"), ("a2", "b1"), ("a4", "b4")}


def _read(path: Path) -> list[Record]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _flatten(record: Record) -> Record:
    text = " ".join(
        str(v) for k, v in record.items() if k != "id" and v not in (None, "")
    )
    return {"id": record["id"], "record": text}


def _summary(
    scored: list[ScoredPair], labels: np.ndarray[Any, Any]
) -> dict[str, float]:
    """F1 of the forced label, and how the three-way answers fared."""
    predicted = np.array([s.forced_label for s in scored])
    tp = int((predicted & (labels == 1)).sum())
    answers = np.array([s.decision.value for s in scored])
    answered = answers != "unsure"
    right = (answers == "match") == (labels == 1)
    return {
        "f1": 2 * tp / (int(predicted.sum()) + int(labels.sum())),
        "unsure_share": float(1 - answered.mean()),
        "answered_accuracy": float(right[answered].mean()) if answered.any() else 0.0,
    }


def small_lists(
    matcher: Matcher,
    left: list[Record],
    right: list[Record],
    pairs: list[tuple[str, str, int]],
    seed: int,
    sizes: tuple[int, int] = (3, 20),
) -> list[ScoredPair]:
    """Each pair scored inside a small sub-list drawn around it."""
    rng = random.Random(seed)
    lrow = {str(r["id"]): r for r in left}
    rrow = {str(r["id"]): r for r in right}
    near_right: dict[str, list[str]] = defaultdict(list)
    near_left: dict[str, list[str]] = defaultdict(list)
    for lid, rid in matcher.candidates(left, right):
        near_right[str(lid)].append(str(rid))
        near_left[str(rid)].append(str(lid))
    left_ids, right_ids = list(lrow), list(rrow)

    def draw(own: str, near: list[str], everyone: list[str], n: int) -> list[str]:
        chosen = {own}
        pool = [x for x in near if x != own]
        rng.shuffle(pool)
        for x in pool[: (n - 1) // 2]:
            chosen.add(x)
        while len(chosen) < min(n, len(everyone)):
            chosen.add(rng.choice(everyone))
        out = sorted(chosen)
        rng.shuffle(out)
        return out

    out = []
    for lid, rid, _ in pairs:
        n_left, n_right = rng.randint(*sizes), rng.randint(*sizes)
        sub_left = [lrow[x] for x in draw(lid, near_left[rid], left_ids, n_left)]
        sub_right = [rrow[x] for x in draw(rid, near_right[lid], right_ids, n_right)]
        out += matcher.score_pairs(sub_left, sub_right, [(lid, rid)])
    return out


def demo(matcher: Matcher) -> list[dict[str, Any]]:
    left = [{"id": i, "record": t} for i, t in DEMO_LEFT]
    right = [{"id": i, "record": t} for i, t in DEMO_RIGHT]
    every = [(a, b) for a, _ in DEMO_LEFT for b, _ in DEMO_RIGHT]
    linked = {(s.left_id, s.right_id): s for s in matcher.link(left, right)}
    rows = []
    for s in matcher.score_pairs(left, right, every):
        if s.probability < 0.01 and (s.left_id, s.right_id) not in DEMO_MATCHES:
            continue
        kept = linked.get((s.left_id, s.right_id))
        rows.append(
            {
                "pair": f"{s.left_id}-{s.right_id}",
                "truth": (s.left_id, s.right_id) in DEMO_MATCHES,
                "p": round(s.probability, 3),
                "answer": s.decision.value,
                "linked": None if kept is None else kept.decision.value,
            }
        )
    return rows


def run(
    directory: Path,
    *,
    flatten: bool,
    seed: int,
    max_pairs: int | None,
    known_entities: bool | None,
    with_demo: bool,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    left, right = _read(directory / "left.jsonl"), _read(directory / "right.jsonl")
    train = [
        (r["left_id"], r["right_id"], int(r["label"]))
        for r in _read(directory / "train.jsonl")
    ]
    valid = [
        (r["left_id"], r["right_id"], int(r["label"]))
        for r in _read(directory / "valid.jsonl")
    ]
    if flatten:
        left, right = [_flatten(r) for r in left], [_flatten(r) for r in right]
        schema = Schema([FieldSpec("record", kind="text")])
    else:
        schema = Schema.infer(left, right)
    matcher = Matcher(
        schema, known_entities=known_entities, random_state=seed, **(options or {})
    )
    matcher.fit(left, right, train, valid)
    fitted = time.perf_counter()
    calibrator, matcher.calibrator = matcher.calibrator, _Uncalibrated()  # type: ignore[assignment]
    raw = np.array([s.probability for s in matcher.score_pairs(left, right, valid)])
    matcher.calibrator = calibrator
    crossfit = _crossfit_f1(raw, np.array([y for _, _, y in valid]), seed)
    pairs = list(valid)
    if max_pairs is not None and len(pairs) > max_pairs:
        pairs = random.Random(seed).sample(pairs, max_pairs)
    labels = np.array([y for _, _, y in pairs])
    whole = matcher.score_pairs(left, right, pairs)
    short = small_lists(matcher, left, right, pairs, seed)
    full = np.array([s.probability for s in whole])
    small = np.array([s.probability for s in short])
    t = matcher.thresholds
    short_regime = getattr(matcher, "short", None)

    result: dict[str, Any] = {
        "benchmark": directory.name,
        # The shared environment may install joinless from another checkout: say
        # which code was measured.
        "joinless": joinless.__file__,
        "flatten": flatten,
        "seed": seed,
        "known_entities": matcher.uses_known_entities,
        "entity_classifier": matcher.uses_entity_classifier,
        "pairs": len(pairs),
        "thresholds": {"low": t.low, "forced": t.forced, "high": t.high},
        "short_thresholds": None
        if short_regime is None
        else {
            "low": short_regime.thresholds.low,
            "forced": short_regime.thresholds.forced,
            "high": short_regime.thresholds.high,
        },
        "mean_abs_diff": float(np.abs(small - full).mean()),
        "mean_abs_diff_matches": float(np.abs(small - full)[labels == 1].mean()),
        "mean_abs_diff_non_matches": float(np.abs(small - full)[labels == 0].mean()),
        "f1_full_crossfit": crossfit,
        "full": _summary(whole, labels),
        "small": _summary(short, labels),
        "answer_changed": float(
            np.mean([a.decision != b.decision for a, b in zip(whole, short)])
        ),
        "seconds": {
            "fit": round(fitted - started, 1),
            "small": round(time.perf_counter() - fitted, 1),
        },
    }
    if with_demo:
        result["demo"] = demo(matcher)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark")
    parser.add_argument("--data", type=Path, default=Path("/root/jl-data"))
    parser.add_argument("--flatten", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument(
        "--known-entities", choices=("auto", "on", "off"), default="auto"
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument(
        "--option",
        action="append",
        default=[],
        help="a Matcher keyword as name=json-value, e.g. short_lists=0.5",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    known = {"auto": None, "on": True, "off": False}[args.known_entities]
    result = run(
        args.data / args.benchmark,
        flatten=args.flatten,
        seed=args.seed,
        max_pairs=args.max_pairs,
        known_entities=known,
        with_demo=args.demo,
        options={
            name: json.loads(value)
            for name, value in (o.split("=", 1) for o in args.option)
        },
    )
    text = json.dumps(result, indent=1)
    print(text, flush=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
