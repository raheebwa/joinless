# SPDX-License-Identifier: MIT
"""What ``joinless engine fit | link | score`` and ``joinless serve`` do.

:mod:`joinless.cli` declares the arguments and imports this module only when one of
these commands runs, so a base install (without the ``engine`` extra) keeps every
other command working. Each function takes the parsed arguments and returns the exit
status: 0 on success, 1 when an input is refused, with the reason on standard error
and no output file written.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, TextIO

from joinless.engine.io import (
    InputError,
    read_pairs,
    read_records,
    scored_to_dict,
    write_jsonl,
)
from joinless.engine.matcher import Matcher, ScoredPair
from joinless.engine.sanctions.screen import Screener, overall_decision
from joinless.engine.sanctions.watchlist import load_watchlist
from joinless.engine.schema import FieldSpec, Schema


def read_schema(path: Path) -> Schema:
    """A schema from a JSON list of ``{"name", "kind", "left"?, "right"?}`` objects."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise InputError(f"{path}: the schema is not valid JSON") from None
    if not isinstance(raw, list):
        raise InputError(f"{path}: the schema must be a JSON list of fields")
    try:
        return Schema([FieldSpec(**spec) for spec in raw])
    except (TypeError, ValueError) as exc:
        raise InputError(f"{path}: bad schema field: {exc}") from None


def load_matcher(path: Path) -> Matcher:
    try:
        return Matcher.load(path)
    except OSError as exc:
        raise InputError(f"{path}: cannot be read ({exc.strerror})") from None


def _refusing(run: Callable[[argparse.Namespace], int]) -> Callable[..., int]:
    def wrapped(args: argparse.Namespace) -> int:
        try:
            return run(args)
        except (InputError, ValueError) as exc:
            print(f"joinless: {exc}", file=sys.stderr)
            return 1

    return wrapped


def _emit(out: Path | None, pairs: Iterable[ScoredPair]) -> Counter[str]:
    rows = [scored_to_dict(p) for p in pairs]
    if out is None:
        _write_stream(sys.stdout, rows)
    else:
        write_jsonl(out, rows)
    return Counter(str(r["decision"]) for r in rows)


def _write_stream(stream: TextIO, rows: Iterable[Mapping[str, Any]]) -> None:
    stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _summary(counts: Counter[str]) -> str:
    total = sum(counts.values())
    parts = ", ".join(f"{counts[d]} {d}" for d in ("match", "unsure", "non-match"))
    return f"{total} pair(s): {parts}"


@_refusing
def fit(args: argparse.Namespace) -> int:
    left, right = read_records(args.left), read_records(args.right)
    train = read_pairs(args.train, labelled=True)
    valid = read_pairs(args.valid, labelled=True)
    schema = read_schema(args.schema) if args.schema else Schema.infer(left, right)
    matcher = Matcher(schema, target_precision=args.target_precision)
    matcher.fit(left, right, train, valid)
    matcher.save(args.out)
    t = matcher.thresholds
    print("fields: " + ", ".join(f"{f.name} ({f.kind})" for f in schema.fields))
    print(
        f"thresholds (fitted on {len(valid)} validation pair(s)): "
        f"t_lo={t.low:.4f} t_hi={t.high:.4f} forced={t.forced:.4f} "
        f"target precision {t.target_precision}"
    )
    print(f"model written to {args.out}")
    return 0


@_refusing
def link(args: argparse.Namespace) -> int:
    matcher = load_matcher(args.model)
    left, right = read_records(args.left), read_records(args.right)
    counts = _emit(args.out, matcher.link(left, right, one_to_one=args.one_to_one))
    print(_summary(counts), file=sys.stderr)
    return 0


@_refusing
def score(args: argparse.Namespace) -> int:
    matcher = load_matcher(args.model)
    left, right = read_records(args.left), read_records(args.right)
    pairs = read_pairs(args.pairs, labelled=False)
    counts = _emit(args.out, matcher.score_pairs(left, right, pairs))
    print(_summary(counts), file=sys.stderr)
    return 0


@_refusing
def screen(args: argparse.Namespace) -> int:
    screener = Screener([e for path in args.watchlist for e in load_watchlist(path)])
    hits = screener.screen(
        args.name,
        birth_date=args.birth_date,
        country=args.country,
        kind=args.kind,
        limit=args.limit,
    )
    result = {
        "decision": str(overall_decision(hits)),
        "hits": [h.to_dict() for h in hits],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
