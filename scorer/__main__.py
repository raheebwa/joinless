# SPDX-License-Identifier: MIT
"""``python -m scorer {submit,check,status}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scorer import core
from scorer.paths import ledger_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scorer")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_submit = sub.add_parser(
        "submit", help="score test predictions and record it in the ledger"
    )
    p_submit.add_argument("bench")
    p_submit.add_argument("predictions", type=Path)
    p_submit.add_argument("--note", required=True)
    p_submit.add_argument("--engine-commit", default=None)
    p_check = sub.add_parser(
        "check", help="validate a predictions file; no score, no ledger entry"
    )
    p_check.add_argument("bench")
    p_check.add_argument("predictions", type=Path)
    sub.add_parser("status", help="list benchmarks and ledger counts")
    args = parser.parse_args(argv)

    try:
        if args.cmd == "submit":
            entry = core.submit(
                args.bench, args.predictions, args.note, args.engine_commit
            )
            print(json.dumps(entry, indent=2))
            print(f"recorded in {ledger_path()}", file=sys.stderr)
        elif args.cmd == "check":
            preds = core.validate(
                args.bench, args.predictions, core.test_pair_ids(args.bench)
            )
            print(
                f"ok: {len(preds)} predictions for {args.bench} (not scored, not recorded)"
            )
        else:
            counts = core.ledger_counts()
            print(f"ledger: {ledger_path()}")
            for bench in core.benchmarks():
                print(f"{bench}\tsubmissions={counts.get(bench, 0)}")
    except core.Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
