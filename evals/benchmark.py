# SPDX-License-Identifier: MIT
"""Answer a benchmark's test pairs with the package's own engine, for the sealed scorer.

    python evals/benchmark.py abt-buy --data DIR --margins CACHE.jsonl --out ANSWERS.jsonl

It fits on DIR/abt-buy/{train,valid}.jsonl, whose pairs are labelled, and answers test.jsonl,
whose pairs are not. A pair is weighed against every other pair of its records, and the
labelled matches are given as confirmed links; ``--alone`` turns both off, and the limit on
how many pairs of a record are read, for the protocol in which a pair must be judged on its
two records only.

The WDC products are one list with themselves, and their test products are new. So for
wdc-unseen, wdc-half and wdc-seen the first look is fitted on DIR/wdc/train.jsonl, the rest
is tuned on DIR/wdc/valid.jsonl, and every record gets at most one partner.

The slow reader's answers are kept in CACHE.jsonl, one {"bench", "pair_id", "margin"} per
line. A pair it lacks is read with ``--reader`` and added; without a reader it counts as not
read, and ``--wanted`` collects which those were.

It prints the F1 on valid, from answers given without the labels of the pair's left record.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from joinless.engine.files import row_of
from joinless.engine.pipeline import Engine, Pair
from joinless.engine.reading import open_reader
from joinless.engine.second import Reader
from joinless.engine.types import Decision, Link

FOLDS = 5


class Part(NamedTuple):
    """One file of pairs. ``labels`` is empty where nobody may know them."""

    bench: str
    split: str
    ids: list[str]
    pairs: list[Pair]
    labels: list[int]


def read_part(data: Path, bench: str, split: str) -> Part:
    part = Part(bench, split, [], [], [])
    with (data / bench / f"{split}.jsonl").open(encoding="utf-8") as lines:
        for found in map(json.loads, lines):
            left, right = (
                row_of({**found[side], "id": found[f"{side}_id"]})
                for side in ("left", "right")
            )
            part.ids.append(found["pair_id"])
            part.pairs.append((left, right))
            if "label" in found:
                part.labels.append(found["label"])
    return part


class Cached:
    """A reader that remembers, and that notes what it was asked and could not answer."""

    def __init__(
        self,
        path: Path,
        parts: Sequence[Part],
        read: Callable[[], Reader] | None = None,
    ) -> None:
        self._path = path
        self._read = read
        self._reader: Reader | None = None
        # WDC gives some pairs in two files, under two names.
        self._names: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
        for part in parts:
            for pair_id, (left, right) in zip(part.ids, part.pairs, strict=True):
                for key in {(left.id, right.id), (right.id, left.id)}:
                    named = self._names.setdefault(key, [])
                    named.append((part.bench, part.split, pair_id))
        self._margin: dict[tuple[str, str], float] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                found = json.loads(line)
                self._margin[found["bench"], found["pair_id"]] = found["margin"]
        self.wanted: dict[str, dict[str, None]] = {}  # ordered, and each pair once

    def margins(self, pairs: Sequence[Pair], /) -> list[float]:
        names = [self._known_as(left.id, right.id) for left, right in pairs]
        missing = [i for i, (b, _, p) in enumerate(names) if (b, p) not in self._margin]
        if missing and self._read:
            self._reader = self._reader or self._read()
            found = self._reader.margins([pairs[i] for i in missing])
            with self._path.open("a", encoding="utf-8") as cache:
                for i, margin in zip(missing, found, strict=True):
                    bench, split, pair_id = names[i]
                    self._margin[bench, pair_id] = margin
                    line = {"bench": bench, "split": split, "pair_id": pair_id}
                    cache.write(json.dumps({**line, "margin": margin}) + "\n")
        elif missing:
            for bench, split, pair_id in (names[i] for i in missing):
                self.wanted.setdefault(f"{bench}/{split}", {})[pair_id] = None
        return [self._margin.get((b, p), float("nan")) for b, _, p in names]

    def _known_as(self, left: str, right: str) -> tuple[str, str, str]:
        """The name a margin is kept under, or else the first one the pair has."""
        names = self._names[left, right]
        return next((n for n in names if (n[0], n[2]) in self._margin), names[0])


class Protocol(NamedTuple):
    """How to learn from labelled pairs, and how to answer the others with the result."""

    parts: tuple[Part, Part]  # train and valid
    tuned: bool  # the first look comes from train alone, and valid is for the rest
    alone: bool
    reader: Reader | None
    options: dict[str, Any]

    def learner(self) -> Callable[[Sequence[int]], Engine]:
        """Learns from train and from the pairs of valid at the places given."""
        train, valid = self.parts
        first: dict[str, Any] = {
            "rivals": not self.alone,
            "confirmed": not (self.alone or self.tuned),
        }
        if self.tuned:
            base = Engine.fit(train.pairs, train.labels, one_list=True, **first)

            def tune(places: Sequence[int]) -> Engine:
                pairs, labels = _at(valid, places)
                return base.tune(
                    pairs, labels, reader=self.reader, one_to_one=not self.alone,
                    **self.options,
                )  # fmt: skip

            return tune

        def fit(places: Sequence[int]) -> Engine:
            pairs, labels = _at(valid, places)
            return Engine.fit(
                train.pairs + pairs, train.labels + labels, reader=self.reader,
                one_to_one=False if self.alone else None, **first, **self.options,
            )  # fmt: skip

        return fit

    def answer(
        self, engine: Engine, pairs: list[Pair], places: Sequence[int]
    ) -> list[Link]:
        """Judge pairs among all others of their records, given the labels of ``places``."""
        if self.alone or self.tuned:
            return engine.score_pairs(pairs, reader=self.reader)
        train, valid = self.parts
        known, labels = _at(valid, places)
        known, labels = train.pairs + known, train.labels + labels
        confirmed = [
            (left.id, right.id)
            for (left, right), label in zip(known, labels, strict=True)
            if label
        ]
        links = engine.score_pairs(
            known + pairs, confirmed=confirmed, reader=self.reader
        )
        return links[len(known) :]


def _at(part: Part, places: Sequence[int]) -> tuple[list[Pair], list[int]]:
    return [part.pairs[i] for i in places], [part.labels[i] for i in places]


def validate(protocol: Protocol, learn: Callable[[Sequence[int]], Engine]) -> str:
    """Answer each fifth of valid's left records after learning from the other fifths."""
    valid = protocol.parts[1]
    numbers = {left.id: 0 for left, _ in valid.pairs}
    dealt = np.random.default_rng(0).permutation(len(numbers)) % FOLDS
    fold = dict(zip(numbers, dealt.tolist(), strict=True))
    counts: Counter[tuple[Decision, int]] = Counter()
    for k in range(FOLDS):
        held = [i for i, (left, _) in enumerate(valid.pairs) if fold[left.id] == k]
        rest = [i for i, (left, _) in enumerate(valid.pairs) if fold[left.id] != k]
        # In one list the held pairs compete with the rest, whose labels stay unused.
        asked = [*held, *rest] if protocol.tuned else held
        links = protocol.answer(learn(rest), _at(valid, asked)[0], rest)
        for i, link in zip(held, links, strict=False):
            counts[link.decision, valid.labels[i]] += 1
    found, wrong = counts[Decision.MATCH, 1], counts[Decision.MATCH, 0]
    matches = sum(valid.labels)
    unsure = counts[Decision.UNSURE, 0] + counts[Decision.UNSURE, 1]
    return (
        f"validation F1 {200 * found / (found + wrong + matches):.2f}, precision "
        f"{100 * found / max(found + wrong, 1):.2f}, recall {100 * found / matches:.2f}, "
        f"{unsure} of {len(valid.pairs)} unsure"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Answer a benchmark's test pairs with the matching engine."
    )
    parser.add_argument("bench")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--margins", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reader", type=Path)
    parser.add_argument("--question", default="product")
    parser.add_argument("--alone", action="store_true")
    parser.add_argument("--band", nargs=2, type=float, default=(0.005, 0.995))
    parser.add_argument("--reads", type=int, default=4)
    parser.add_argument("--wanted", type=Path, help="Add the pairs left unread here.")
    parser.add_argument("--no-validation", action="store_true")
    args = parser.parse_args(argv)

    tuned = args.bench.startswith("wdc-")
    source = "wdc" if tuned else args.bench
    train, valid = (read_part(args.data, source, s) for s in ("train", "valid"))
    test = read_part(args.data, args.bench, "test")

    def say(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    def opened() -> Reader:
        return open_reader(args.reader, args.question, say)

    reader = Cached(args.margins, (train, valid, test), opened if args.reader else None)
    options = {
        "read_band": tuple(args.band),
        "reads": sys.maxsize if args.alone else args.reads,
    }
    protocol = Protocol((train, valid), tuned, args.alone, reader, options)
    learn = protocol.learner()

    everything = range(len(valid.pairs))
    links = protocol.answer(learn(everything), test.pairs, everything)
    with args.out.open("w", encoding="utf-8") as out:
        for pair_id, link in zip(test.ids, links, strict=True):
            line: dict[str, object] = {
                "pair_id": pair_id,
                "match": int(link.decision is Decision.MATCH),
            }
            if link.decision is Decision.UNSURE:
                line["unsure"] = True
            out.write(json.dumps(line) + "\n")
    _report(reader, args.wanted)
    decided = Counter(link.decision.value for link in links)
    print(f"{args.bench}: test answered {dict(decided)}", flush=True)
    if not args.no_validation:
        print(f"{args.bench}: {validate(protocol, learn)}", flush=True)
        _report(reader, args.wanted)
    return 0


def _report(reader: Cached, path: Path | None) -> None:
    unread = {part: len(ids) for part, ids in reader.wanted.items()}
    print(f"wanted but not read: {unread or 'none'}", flush=True)
    if path:
        whole = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for part, ids in reader.wanted.items():
            whole[part] = [*dict.fromkeys([*whole.get(part, []), *ids])]
        path.write_text(json.dumps(whole), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
