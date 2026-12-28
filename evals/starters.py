# SPDX-License-Identifier: MIT
"""Fit the ready-made models, for customers who have no labelled pairs yet.

    python evals/starters.py --data /srv/joinless-data --margins MARGINS.jsonl --out DIR

One model per domain, from the pairs ``evals/history.py`` collected. Each is fitted on
DIR/history-<domain>/train.jsonl and tried on valid.jsonl, whose records are all others. The
model written weighs a pair against its rivals, and has learned from a reader where the
margins, or ``--reader`` to read what they lack, allow it; it works without one too.

Where too few matches fell into the sample, records known to have one were added, marked
``added``. A list in use has fewer, so the model is told the share there was before, and in
the figures a record with a match counts for as much less.

No model is part of the repository: what this writes is to be kept elsewhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a script, only evals/ itself is on the path
    sys.path.insert(0, str(ROOT))

from evals.benchmark import Cached, Part, read_part, report
from joinless.engine.pipeline import Engine
from joinless.engine.reading import open_reader
from joinless.engine.second import Reader
from joinless.engine.types import Decision, Link

# What the reader is asked. The first look alone is right about nearly every paper.
QUESTIONS = {"companies": "party", "papers": None, "products": "product"}
BAND = (0.005, 0.995)  # as in evals/benchmark.py: half the reading of the wider default


def drawn(data: Path, parts: Sequence[Part]) -> tuple[float, float]:
    """The share of matches as they fell, and what a record with a match counts for."""
    fell = matches = every = 0
    for part in parts:
        with (data / part.bench / f"{part.split}.jsonl").open(encoding="utf-8") as rows:
            for row in map(json.loads, rows):
                every += row["label"]
                if not row.get("added"):
                    fell += 1
                    matches += row["label"]
    return matches / fell, matches / every


def figures(part: Part, links: Sequence[Link], weight: float) -> str:
    """How right the answers are on records drawn as they fall."""
    matched = {a.id for (a, _), y in zip(part.pairs, part.labels, strict=True) if y}
    records = {a.id: weight if a.id in matched else 1.0 for a, _ in part.pairs}
    sums = dict.fromkeys(("found", "wrong", "missed", "handed", "unsure", "pairs"), 0.0)
    for link, label in zip(links, part.labels, strict=True):
        counts = records[link.left]
        said, unsure = (link.decision is d for d in (Decision.MATCH, Decision.UNSURE))
        sums["pairs"] += counts
        sums["unsure"] += counts * unsure
        sums["found"] += counts * (said and label)
        sums["wrong"] += counts * (said and not label)
        sums["missed"] += counts * (label and not said)
        sums["handed"] += counts * (label and unsure)
    found, wrong, missed = sums["found"], sums["wrong"], sums["missed"]
    handed = sums["handed"]  # missed, but not silently: a person gets to see them
    per = 1000 / sum(records.values())
    return (
        f"F1 {200 * found / (2 * found + wrong + missed):.1f}, "
        f"precision {100 * found / max(found + wrong, 1e-9):.1f}, "
        f"recall {100 * found / (found + missed):.1f}, "
        f"unsure {100 * sums['unsure'] / sums['pairs']:.1f}% of pairs, per 1,000 records "
        f"{wrong * per:.0f} wrong, {(missed - handed) * per:.0f} missed and "
        f"{handed * per:.0f} left to a person"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit a ready-made model per domain, and say how good it is."
    )
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--margins", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reader", type=Path)
    parser.add_argument("--wanted", type=Path, help="Add the pairs left unread here.")
    parser.add_argument("--precision", type=float)
    parser.add_argument("--domain", choices=QUESTIONS, action="append")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    def say(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    for domain in args.domain or QUESTIONS:
        question = QUESTIONS[domain]
        bench = f"history-{domain}"
        train, valid = (read_part(args.data, bench, s) for s in ("train", "valid"))
        share, weight = drawn(args.data, (train, valid))
        print(f"{domain}: matches are {share:.1%} of pairs", flush=True)

        def opened(question: str = question or "") -> Reader:
            return open_reader(args.reader, question, say)

        reader = Cached(args.margins, (train, valid), opened if args.reader else None)
        asked = reader if question else None
        for rivals in (False, True):
            engine = Engine.fit(
                train.pairs, train.labels, rivals=rivals, share=share,
                precision=args.precision, reader=asked, read_band=BAND,
                question=question or "",
            )  # fmt: skip
            for told in (None, asked) if asked else (None,):
                print(
                    f"  {'with rivals' if rivals else 'alone'}, "
                    f"{'with' if told else 'without'} the reader: "
                    + figures(
                        valid, engine.score_pairs(valid.pairs, reader=told), weight
                    ),
                    flush=True,
                )
        engine.save(args.out / f"{domain}.json")
        report(reader, args.wanted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
