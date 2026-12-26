# SPDX-License-Identifier: MIT
"""Run the synthetic alias evaluation of the sanctions edition and write a record.

    python scripts/evaluate_sanctions.py --cache DIR [--source us-ofac-sdn ...]

For each source in the cache written by ``scripts/fetch_sanctions_lists.py``, this
builds the cases of :mod:`joinless.engine.sanctions.evaluation` (held-out list aliases
as positives, made-up hard negatives), screens them with the shipped default
thresholds, and writes one JSON record to ``benchmarks/`` naming the hardware, OS,
Python and package versions, and the SHA-256 of every list file used.

It also reports the thresholds the documented rules would choose **on the
development half alone**, so the shipped defaults can be checked against them:
``match`` is the lowest threshold sending at most 0.5% of development negatives to a
match, ``review`` the highest keeping at least 80% of development spelling variants.

The name scorer was fitted on the development half of one list (``scorer_fitted_on``
in the record, normally OFAC): that list's development figures are in-sample, its
test figures and every other list's figures are not.

This is not the OpenSanctions benchmark, and no labelled data is used.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from joinless.engine.sanctions import _fitted
from joinless.engine.sanctions.evaluation import (
    build_cases,
    report,
    score_cases,
    threshold_for_recall,
    threshold_for_review_rate,
)
from joinless.engine.sanctions.screen import MATCH_THRESHOLD, REVIEW_THRESHOLD, Screener
from joinless.engine.sanctions.watchlist import load_watchlist

ROOT = Path(__file__).resolve().parent.parent


def _environment() -> dict[str, object]:
    versions: dict[str, str | None] = {}
    for package in ("joinless", "rapidfuzz", "anyascii"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "packages": versions,
    }


def evaluate(cache: Path, source: str, negatives: int, seed: int) -> dict[str, object]:
    entries = load_watchlist(cache / source)
    reduced, cases = build_cases(entries, seed=seed)
    positives = [c for c in cases if c.truth is not None]
    pool = [c for c in cases if c.truth is None]
    random.Random(seed + 1).shuffle(pool)
    sampled = [
        c
        for split in ("dev", "test")
        for c in [p for p in pool if p.split == split][:negatives]
    ]
    screener = Screener(reduced)
    start = time.perf_counter()
    scored = score_cases(screener, [*positives, *sampled])
    elapsed = time.perf_counter() - start
    dev = [s for s in scored if s.case.split == "dev"]
    dev_variants = [s for s in dev if s.case.truth is None or s.case.variant]
    return {
        "entries": len(entries),
        "names": screener.describe()["names"],
        "negatives_available": len(pool),
        "seconds_screening": round(elapsed, 1),
        "ms_per_query": round(1000 * elapsed / max(len(scored), 1), 2),
        "thresholds_from_dev_rules": {
            "match": threshold_for_review_rate(dev, 0.005),
            "review": threshold_for_recall(dev_variants, 0.80),
        },
        "report": report(
            scored, match_threshold=MATCH_THRESHOLD, review_threshold=REVIEW_THRESHOLD
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source", action="append", default=None)
    parser.add_argument("--negatives-per-split", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    manifest_path = args.cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    sources = args.source or sorted(p.name for p in args.cache.iterdir() if p.is_dir())
    now = datetime.now(UTC)
    record = {
        "kind": "sanctions-synthetic-alias-evaluation",
        "not": "This is not the OpenSanctions benchmark; no labelled pairs are used.",
        "created_at": now.isoformat(timespec="seconds"),
        "environment": _environment(),
        "seed": args.seed,
        "negatives_per_split": args.negatives_per_split,
        "shipped_thresholds": {"match": MATCH_THRESHOLD, "review": REVIEW_THRESHOLD},
        "lists": {s: manifest.get(s) for s in sources},
        "scorer_fitted_on": {k: v for k, v in _fitted.FITTED_ON.items() if k != "list"},
        "results": {},
    }
    for source in sources:
        print(f"evaluating {source}", file=sys.stderr)
        record["results"][source] = evaluate(  # type: ignore[index]
            args.cache, source, args.negatives_per_split, args.seed
        )
    out = args.out or ROOT / "benchmarks" / f"{now:%Y%m%dT%H%M%SZ}-sanctions-eval.json"
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"record written to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
