# SPDX-License-Identifier: MIT
"""``Engine``: the one object callers use to fit, link, score and save (RFC-0006).

**How memory stays bounded.** A pair is judged against every candidate of both its records.
A left record's candidates arrive together; a right record's are scattered over the whole
left list, so no pair can be scored before the last one has been compared. ``link`` therefore
goes over the pairs twice and keeps them on disk in between:

1. compare each candidate pair, write its evidence to a temporary file, and update a running
   best two per record (:class:`~joinless.engine.compare.Rivals`);
2. read the evidence back in batches, add how far each pair leads its rivals, and score it.

What stays in memory is about 60 bytes per record (140 within one list), one batch, the word statistics of a
sample, and the pairs likely enough to be reported or read. The number of candidates does not matter.

**The second look.** A ``reader`` is a slow, better judge of two texts. An engine fitted with
one asks it about the doubtful pairs only (:mod:`joinless.engine.second`). The engine keeps
its first look and that look's own policy, so it still works where the reader is missing, and
then says so in the reason of every link.

**One list.** To find the records of one list that are the same, its rows stand on both sides
of every pair. An identifier is then one record wherever it stands, so rivals, confirmed links
and the assignment are counted over both sides together. Everywhere below, a record has one
number, and two lists share none: that is all it takes.
"""

from __future__ import annotations

import json
import math
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import chain, islice
from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from joinless.engine.assign import FLOOR, assign
from joinless.engine.compare import (
    CONFIRMED,
    GENERAL,
    RANKED,
    RIVALRY,
    Comparer,
    Confirmed,
    Field,
    Floats,
    Ints,
    Profile,
    Rivals,
    Role,
    Schema,
    evidence_names,
    infer_schema,
)
from joinless.engine.decide import Policy, Verdict
from joinless.engine.index import Index
from joinless.engine.model import Doubles, TreeModel, UnusableModel
from joinless.engine.second import READER, Flags, Reader, SecondLook, learn
from joinless.engine.types import Link, Row, ScoredPair

SCHEMA = "joinless/engine@1"

Pair = tuple[Row, Row]

_RANKED_AT = [GENERAL.index(name) for name in RANKED]

_BATCH = 4096  # pairs compared, or read back, at once
_PROFILES = 4096  # prepared right-hand rows kept for reuse
_SAMPLE = 100_000  # rows of each list that word statistics are counted on
_FEWEST = 10  # labelled matches to tune on: two in each fifth held out, or none may be
# Rivals this close are left to a person. On two validation sets it cost no F1, and 0.05
# took two right links from WDC Products and caught no wrong one.
_TIE = 0.02
_FEW = 0.05  # repeated matches up to this share are taken for labelling slips


class Engine:
    """A schema, a fitted model and a policy, ready to link lists that follow the schema."""

    def __init__(
        self,
        schema: Schema,
        model: TreeModel,
        policy: Policy,
        second: SecondLook | None = None,
    ) -> None:
        self.schema = schema
        self.model = model
        self.policy = policy
        self.second = second
        produced = {name: i for i, name in enumerate(_names(schema))}
        if unknown := [name for name in model.names if name not in produced]:
            raise UnusableModel(
                f"this schema does not produce the evidence {unknown[0]!r}"
            )
        self._columns = [produced[name] for name in model.names]

    @classmethod
    def fit(
        cls,
        pairs: Sequence[Pair],
        labels: Sequence[int],
        *,
        schema: Schema | None = None,
        rivals: bool = True,
        confirmed: bool = True,
        precision: float | None = None,
        one_to_one: bool | None = None,
        reader: Reader | None = None,
        read_band: tuple[float, float] = (0.001, 0.995),
        reads: int = 4,
        question: str = "",
        one_list: bool = False,
        share: float | None = None,
        **options: Any,
    ) -> Self:
        """Learn from labelled pairs. ``options`` go to :func:`joinless.engine.fit.fit`.

        With ``rivals`` the model also weighs a pair against the other candidates of its
        records; without, it judges each pair alone. For rivalry to teach the right thing the
        pairs must be all the candidates of their records, and some records must have no
        match, or the model learns that the best candidate on offer is always right.

        With ``confirmed`` it also learns, from the other matches in ``labels``, what a link a
        record already has says about a second. Every pair is then learned from twice, with
        and without that knowledge, so that the engine works as well before any link has been
        confirmed.

        Thresholds are the best for F1, or the ones that reach ``precision``, on pairs the
        scoring model had not seen. Unless ``one_to_one`` says, links are kept one to one
        when the matches given already are, or very nearly. One to one within one list, only
        pairs that then survive are counted, as they will be when linking. That is as good as
        the labels are complete: a sample that lacks a record's true partner, or its rivals,
        shows a pair winning that would have lost, or the other way round.

        With a ``reader``, pairs whose first probability lies inside ``read_band`` are read
        too, at most the ``reads`` likeliest of each left record, and the engine learns how
        far to trust what it says. Give the same reader to :meth:`link`, asking the same:
        ``question`` is a name for what it is asked, and is saved with the engine.

        With ``one_list`` both sides of the pairs come from one list, whose records are to be
        linked with one another. A ``schema`` for one list says so itself.

        ``share`` is the share of matches among the pairs that will be compared, 0.01 for one
        in a hundred, where the labelled pairs were picked and hold more or fewer. Without it
        they are taken to be like the lists.
        """
        from joinless.engine.fit import fit

        if not pairs:
            raise ValueError("fitting needs labelled pairs, and none were given")
        one_list = one_list or (schema is not None and schema.one_list)
        rows = _Rows(pairs, one_list)
        schema = schema or infer_schema([*rows.left.values()], [*rows.right.values()])
        schema = replace(schema, one_list=one_list)
        matches = [k for k, label in zip(rows.keys, labels, strict=True) if label]
        left_out = {*(() if rivals else RIVALRY), *(() if confirmed else CONFIRMED)}
        names = [name for name in _names(schema) if name not in left_out]
        columns = [_names(schema).index(name) for name in names]
        everything = _evidence(_comparer(schema, rows), rows, matches)
        evidence = everything[:, columns]
        once, which = rows.distinct()
        truth = rows.agreed(labels)
        # A pair given twice, or once each way round, must be held out as one.
        given = np.asarray(options.pop("groups", range(len(pairs))))[once]
        groups = given[which].tolist()
        known = _linked(schema, everything[once])
        if confirmed:
            unaware = evidence.copy()
            unaware[:, [names.index(name) for name in CONFIRMED]] = np.nan
            evidence = np.vstack([evidence, unaware])
            labels, groups = [*labels] * 2, groups * 2
        worth = _worth(truth, share)
        model, held_out = fit(
            evidence, labels, names, groups=groups, worth=worth, **options
        )
        views = [(held_out[once], known)]
        if confirmed:
            views.append((held_out[len(pairs) + once], np.zeros_like(known)))
        else:
            known[:] = False
        if one_to_one is None:
            one_to_one = _repeated(matches, one_list) <= _FEW
        return cls._decided(
            schema,
            model,
            rows,
            views,
            truth,
            given.tolist(),
            precision=precision,
            one_to_one=one_to_one,
            reader=reader,
            read_band=read_band,
            reads=reads,
            question=question,
            worth=worth,
        )

    def tune(
        self,
        pairs: Sequence[Pair],
        labels: Sequence[int],
        *,
        precision: float | None = None,
        one_to_one: bool | None = None,
        reader: Reader | None = None,
        read_band: tuple[float, float] = (0.001, 0.995),
        reads: int = 4,
        question: str = "",
        share: float | None = None,
    ) -> Engine:
        """The same first look, with thresholds, and a second look, learned from new pairs.

        For a list unlike the ones the model was fitted on, of which a few hundred pairs
        have been checked. **They must be pairs the model was not fitted on**: it is far too
        sure of those, and the thresholds would be as well.

        Everything else is as for :meth:`fit`, except that ``one_to_one`` stays as it was
        unless given, since a few pairs do not show whether links are.
        """
        rows = _Rows(pairs, self.schema.one_list)
        truth = rows.agreed(labels)
        matches = int(np.sum(truth))
        if min(matches, len(truth) - matches) < _FEWEST:
            raise ValueError(
                f"tuning needs at least {_FEWEST} matches and {_FEWEST} non-matches, and "
                f"was given {matches} and {len(truth) - matches}"
            )
        once, _ = rows.distinct()
        linked = [k for k, label in zip(rows.keys, labels, strict=True) if label]
        comparer = _comparer(self.schema, rows)
        views = []
        heeds = not set(CONFIRMED).isdisjoint(self.model.names)
        for confirmed in [linked, []] if heeds else [[]]:
            everything = _evidence(comparer, rows, confirmed)[once]
            chances = self.model.probability(everything[:, self._columns])
            views.append((chances, _linked(self.schema, everything)))
        return self._decided(
            self.schema,
            self.model,
            rows,
            views,
            truth,
            range(len(once)),
            precision=precision,
            one_to_one=self.policy.one_to_one if one_to_one is None else one_to_one,
            reader=reader,
            read_band=read_band,
            reads=reads,
            question=question,
            worth=_worth(truth, share),
            few=True,
        )

    @classmethod
    def _decided(
        cls,
        schema: Schema,
        model: TreeModel,
        rows: _Rows,
        views: Sequence[tuple[Doubles, Flags]],
        truth: NDArray[Any],
        groups: Sequence[Any],
        *,
        precision: float | None,
        one_to_one: bool,
        reader: Reader | None,
        read_band: tuple[float, float],
        reads: int,
        question: str,
        worth: float,
        few: bool = False,
    ) -> Self:
        """Choose the policies, and learn the second look if there is a reader.

        A view is one state of knowledge the distinct pairs were scored under, by a model
        that had not seen them. ``few`` pairs are smoothed before the best F1 is sought. For
        a precision they are not: ten matches would never prove one of 95%.
        """
        from joinless.engine.fit import smoothed

        once, _ = rows.distinct()
        rest: dict[str, Any] = {
            "one_to_one": one_to_one,
            "margin": _TIE if one_to_one else 0.0,
            "worth": worth,
        }

        def choose(chances: Doubles, truth: NDArray[Any]) -> Policy:
            if one_to_one and schema.one_list:
                keys = [rows.keys[i] for i in once]
                kept = np.concatenate(
                    [_survivors(keys, view) for view in np.split(chances, len(views))]
                )
                if precision is None:  # a match that lost is still a match not found
                    chances = np.where(kept, chances, 0.0)
                else:
                    chances, truth = chances[kept], truth[kept]
            if precision is None:
                if few:
                    truth = smoothed(chances, truth)
                return Policy.for_f1(chances, truth, **rest)
            return Policy.for_precision(chances, truth, precision, **rest)

        policy = choose(
            np.concatenate([chances for chances, _ in views]),
            np.tile(truth, len(views)),
        )
        if reader is None:
            return cls(schema, model, policy)
        second = learn(
            rows.places()[once],
            views,
            truth,
            groups,
            lambda wanted: _margins(reader, lambda i: rows.pair(once[i]), wanted),
            choose,
            band=read_band,
            reads=reads,
            one_list=schema.one_list,
            rivals=not set(RIVALRY).isdisjoint(model.names),
            question=question,
            worth=worth,
        )
        return cls(schema, model, policy, second)

    def score_pairs(
        self,
        pairs: Sequence[Pair],
        background: Iterable[Row] | Comparer = (),
        *,
        confirmed: Iterable[tuple[str, str]] = (),
        reader: Reader | None = None,
    ) -> list[Link]:
        """Judge the pairs given, together, and answer in their order.

        How rare a word is and how strong a rival is are both measured on these pairs, so
        pass every candidate at once. For only a few pairs, give ``background``, rows of the
        right-hand list, so that common words are seen to be common. To ask often, count that
        list once: ``Comparer(engine.schema, (), rows)`` can be passed as the background, and
        the pairs themselves are then not counted. ``confirmed`` and ``reader`` are as for
        :meth:`link`.
        """
        policy = self.policy_for(reader)
        if not pairs:
            return []
        rows = _Rows(pairs, self.schema.one_list)
        if not isinstance(background, Comparer):
            background = _comparer(self.schema, rows, background)
        elif background.schema != self.schema:
            raise ValueError("the background was prepared under another schema")
        everything = _evidence(background, rows, confirmed)
        evidence = everything[:, self._columns]
        once, which = rows.distinct()
        chances, margins = self._look_again(
            reader,
            rows.places()[once],
            self.model.probability(evidence[once]),
            _linked(self.schema, everything[once]),
            lambda i: rows.pair(once[i]),
        )
        scored = [
            ScoredPair(left, right, chance)
            for (left, right), chance in zip(
                (rows.keys[i] for i in once), chances.tolist(), strict=True
            )
        ]
        verdicts = self._judge(scored, policy)
        return [
            self._link(
                replace(scored[at], left=left.id, right=right.id),
                verdicts[scored[at]],
                evidence[i],
                margins[at],
                first_look_only=reader is None and self.second is not None,
            )
            for i, ((left, right), at) in enumerate(
                zip(pairs, which.tolist(), strict=True)
            )
        ]

    def link(
        self,
        left: Iterable[Row],
        right: Iterable[Row] | None = None,
        *,
        limit: int = 20,
        confirmed: Iterable[tuple[str, str]] = (),
        reader: Reader | None = None,
    ) -> Iterator[Link]:
        """Yield every pair at least as likely as the policy's ``unsure_from``.

        Each left record is compared with its ``limit`` best candidates. One that appears in
        no link had no candidate worth a look.

        An engine fitted on one list takes one list, and compares its records with one
        another. Each pair comes once, with the smaller identifier, as text, on the left.
        Three copies of one thing are three links, unless the policy is one to one.

        ``confirmed`` holds the identifiers, left then right, of links a person has already
        accepted. Each speaks for or against any other link for its records, as much as the
        labelled pairs showed, so give every one there is, not only the new ones.

        ``reader`` is the one the engine was fitted with. Without it the engine answers from
        its first look alone, and the reason says so.
        """
        policy = self.policy_for(reader)
        one_list = self.schema.one_list
        if one_list != (right is None):
            raise ValueError(
                "this engine was fitted on one list, and links the records of one"
                if one_list
                else "this engine was fitted on two lists: give it both"
            )
        with (
            tempfile.TemporaryDirectory(prefix="joinless-") as scratch,
            ExitStack() as tables,
        ):
            ours = theirs = tables.enter_context(
                closing(_Table(left, "left", "the list" if one_list else ""))
            )
            if right is not None:
                theirs = tables.enter_context(closing(_Table(right, "right")))
            if not len(ours) or not len(theirs):
                return
            for table in (ours, theirs):
                table.require(self.schema)
            comparer = Comparer(
                self.schema, ours.sample(), () if one_list else theirs.sample()
            )
            links = Confirmed(confirmed, one_list=one_list)
            index = Index.build(theirs, directory=Path(scratch) / "index")
            compared = _Compared(
                Path(scratch),
                len(comparer.names) + len(CONFIRMED),
                len(ours),
                0 if one_list else len(theirs),
            )
            candidates = (
                _within(ours, index, limit)
                if one_list
                else (
                    (key, found.id)
                    for key, several in index.candidates_many(ours, limit)
                    for found in several
                )
            )
            for places, evidence in _compare(comparer, links, ours, theirs, candidates):
                compared.add(places, evidence)

            # Pairs below this are neither reported nor worth a second look.
            floor = self._competes_from(policy)
            if reader is not None and self.second is not None:
                floor = min(floor, self.second.band[0])
            found: list[tuple[Ints, Ints, Doubles, Flags]] = []
            for start, places, evidence in compared.batches():
                chances = self.model.probability(evidence[:, self._columns])
                near = np.flatnonzero(chances >= floor)
                linked = _linked(self.schema, evidence[near])
                found.append((start + near, places[near], chances[near], linked))
            if not found:
                return
            at, places, chances, known = map(np.concatenate, zip(*found, strict=True))
            chances, margins = self._look_again(
                reader,
                places + compared.shift,
                chances,
                known,
                lambda i: (ours.row(places[i, 0]), theirs.row(places[i, 1])),
            )
            place = {
                ScoredPair(
                    ours.at(places[i, 0]), theirs.at(places[i, 1]), float(chances[i])
                ): i
                for i in np.flatnonzero(chances >= self._competes_from(policy))
            }
            verdicts = self._judge([*place], policy)
            for pair, i in place.items():
                if pair.probability < policy.unsure_from:
                    continue
                shown = compared.one(at[i])[self._columns]
                yield self._link(
                    pair,
                    verdicts[pair],
                    shown,
                    margins[i],
                    first_look_only=reader is None and self.second is not None,
                )

    def policy_for(self, reader: Reader | None) -> Policy:
        """The policy that decides, which depends on whether the reader is there."""
        if reader is None:
            return self.policy
        if self.second is None:
            raise ValueError(
                "this engine was fitted without a reader, so it has not learned how far "
                "to trust one: give the reader to Engine.fit first"
            )
        return self.second.policy

    def _look_again(
        self,
        reader: Reader | None,
        places: Ints,
        chances: Doubles,
        known: Flags,
        pair: Callable[[int], Pair],
    ) -> tuple[Doubles, Doubles]:
        """The final probabilities, and what the reader said: NaN where it was not asked."""
        margins = np.full(len(chances), np.nan)
        if reader is None or self.second is None:
            return chances, margins
        wanted = np.flatnonzero(
            self.second.wants(places, chances, one_list=self.schema.one_list)
        )
        margins[wanted] = _margins(reader, pair, wanted)
        return self.second.probability(places, chances, margins, known), margins

    def _competes_from(self, policy: Policy) -> float:
        """In one list, pairs too unlikely to report still have a say in who gets whom."""
        if policy.one_to_one and self.schema.one_list:
            return min(policy.unsure_from, FLOOR)
        return policy.unsure_from

    def _judge(
        self, scored: Sequence[ScoredPair], policy: Policy
    ) -> dict[ScoredPair, Verdict]:
        decide = policy.decide
        verdicts = {pair: decide(pair.probability) for pair in scored}
        if policy.one_to_one:
            kept, dropped = assign(
                (p for p in scored if p.probability >= self._competes_from(policy)),
                one_list=self.schema.one_list,
            )
            rival: dict[ScoredPair, float] = {}
            for pair, winner in dropped:
                rival[winner] = max(rival.get(winner, 0.0), pair.probability)
                verdicts[pair] = decide(
                    pair.probability, winner.probability, displaced=True
                )
            for pair in kept:
                verdicts[pair] = decide(pair.probability, rival.get(pair))
        return verdicts

    def _link(
        self,
        pair: ScoredPair,
        verdict: Verdict,
        evidence: Floats,
        margin: float,
        *,
        first_look_only: bool,
    ) -> Link:
        names = (*self.model.names, READER)
        values = (*evidence.tolist(), float(margin))
        shown = {
            name: value
            for name, value in zip(names, values, strict=True)
            if not math.isnan(value)
        }
        decision, reason = verdict
        if first_look_only:
            reason += "; judged without the reader this engine was fitted with"
        return Link(pair.left, pair.right, pair.probability, decision, reason, shown)

    def save(self, path: Path) -> None:
        document: dict[str, Any] = {
            "schema": SCHEMA,
            "fields": [asdict(field) for field in self.schema.fields],
            "policy": asdict(self.policy),
            "model": self.model.to_json(),
        }
        if self.schema.one_list:
            document["one_list"] = True
        if self.second is not None:
            document["second"] = asdict(self.second)
        path.write_text(json.dumps(document), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            if document["schema"] != SCHEMA:
                raise UnusableModel(
                    f"expected schema {SCHEMA!r}, found {document['schema']!r}"
                )
            fields = [
                Field(f["left"], f["right"], Role(f["role"]))
                for f in document["fields"]
            ]
            if not isinstance(one_list := document.get("one_list", False), bool):
                raise TypeError("one_list is neither true nor false")
            return cls(
                Schema(tuple(fields), one_list),
                TreeModel.from_json(document["model"]),
                Policy(**document["policy"]),
                SecondLook.from_json(document["second"])
                if "second" in document
                else None,
            )
        except UnusableModel:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise UnusableModel(
                f"this is not a whole engine file: {error!r}"
            ) from error


def _repeated(matches: Sequence[tuple[str, str]], one_list: bool) -> float:
    """The larger share, over the two lists, of matches whose record has another match."""
    shares = []
    sides = [[*chain(*matches)]] if one_list else zip(*matches, strict=True)
    for records in sides:
        times = Counter(records)
        shares.append(sum(times[r] > 1 for r in records) / len(records))
    return max(shares)


def _worth(truth: NDArray[Any], share: float | None) -> float:
    """How many pairs a match counts for, so that matches make up the share stated."""
    if share is None:
        return 1.0
    if not 0 < share < 1:
        raise ValueError("the share of matches is a part of all pairs, between 0 and 1")
    matches = float(np.sum(truth))
    return share / (1 - share) * (len(truth) - matches) / max(matches, 1.0)


def _survivors(keys: Sequence[tuple[str, str]], chances: Doubles) -> NDArray[np.bool_]:
    """Which pairs of one list are kept when each record gets one partner."""
    pairs = [
        ScoredPair(left, right, chance)
        for (left, right), chance in zip(keys, chances.tolist(), strict=True)
    ]
    kept = {*assign((p for p in pairs if p.probability >= FLOOR), one_list=True).kept}
    return np.array([pair in kept for pair in pairs])


class _Rows:
    """The distinct rows of some pairs. In one list, both sides are the same rows."""

    def __init__(self, pairs: Iterable[Pair], one_list: bool) -> None:
        self.one_list = one_list
        self.keys: list[tuple[str, str]] = []
        self.left: dict[str, Row] = {}
        self.right: dict[str, Row] = self.left if one_list else {}
        names = (
            ("the list", "the list")
            if one_list
            else ("the left list", "the right list")
        )
        for left, right in pairs:
            for name, side, row in zip(
                names, (self.left, self.right), (left, right), strict=True
            ):
                if side.setdefault(row.id, row) != row:
                    raise ValueError(
                        f"identifier {row.id!r} names two different rows of {name}"
                    )
            if one_list and left.id == right.id:
                raise ValueError(f"record {left.id!r} is paired with itself")
            key = left.id, right.id
            # Comparing is not quite symmetric, so one list needs a rule for who is left.
            self.keys.append((min(key), max(key)) if one_list else key)

    def places(self) -> Ints:
        """The two records of each pair, by number: the left list's first, then the right's."""
        lefts = {key: i for i, key in enumerate(self.left)}
        rights = lefts
        if not self.one_list:
            rights = {key: i for i, key in enumerate(self.right, start=len(lefts))}
        return np.array([(lefts[a], rights[b]) for a, b in self.keys], dtype=np.int64)

    def distinct(self) -> tuple[Ints, Ints]:
        """Where each pair is first named, and for every pair which of those it is.

        A pair given twice must not be its own rival.
        """
        numbers: dict[tuple[str, str], int] = {}
        which = np.array([numbers.setdefault(k, len(numbers)) for k in self.keys])
        return np.unique(which, return_index=True)[1], which

    def agreed(self, labels: Sequence[int]) -> NDArray[Any]:
        """The label of each distinct pair."""
        once, which = self.distinct()
        given = np.asarray(labels)
        truth = given[once]
        if len(contrary := np.flatnonzero(given != truth[which])):
            left, right = self.keys[contrary[0]]
            raise ValueError(f"pair {left!r}, {right!r} is labelled both 0 and 1")
        return np.asarray(truth)

    def pair(self, i: int) -> Pair:
        left, right = self.keys[i]
        return self.left[left], self.right[right]


def _names(schema: Schema) -> tuple[str, ...]:
    return evidence_names(schema) + CONFIRMED + RIVALRY


def _linked(schema: Schema, everything: Floats) -> Flags:
    """Whether each record of a pair has another confirmed link."""
    at = _names(schema).index(CONFIRMED[0])
    return np.asarray(everything[:, at : at + len(CONFIRMED)] > 0)


class _Pairs(Sequence[Pair]):
    """Pairs whose rows are fetched when asked for, as a list to be read may be long."""

    def __init__(self, pair: Callable[[int], Pair], chosen: Ints) -> None:
        self._pair = pair
        self._chosen = chosen.tolist()

    def __len__(self) -> int:
        return len(self._chosen)

    def __getitem__(self, at: Any) -> Any:
        if isinstance(at, slice):
            return [self._pair(i) for i in self._chosen[at]]
        return self._pair(self._chosen[at])


def _margins(
    reader: Reader, pair: Callable[[int], Pair], chosen: Ints
) -> Sequence[float]:
    if not len(chosen):
        return []
    margins = reader.margins(_Pairs(pair, chosen))
    if len(margins) != len(chosen):
        raise ValueError(
            f"the reader was asked about {len(chosen)} pairs and answered {len(margins)}"
        )
    return margins


def _comparer(schema: Schema, rows: _Rows, background: Iterable[Row] = ()) -> Comparer:
    others = () if rows.one_list else rows.right.values()
    return Comparer(schema, rows.left.values(), chain(others, background))


def _evidence(
    comparer: Comparer, rows: _Rows, confirmed: Iterable[tuple[str, str]] = ()
) -> Floats:
    """All evidence for pairs held in memory, in the order of ``_names``."""
    ours = {key: comparer.left(row) for key, row in rows.left.items()}
    theirs = ours
    if not rows.one_list:
        theirs = {key: comparer.right(row) for key, row in rows.right.items()}
    evidence = comparer.evidence((ours[a], theirs[b]) for a, b in rows.keys)
    places, (once, _) = rows.places(), rows.distinct()
    ranked = evidence[:, _RANKED_AT]
    rivals = Rivals(len(ours) + len(theirs))
    for side in (0, 1):
        rivals.add(places[once, side], ranked[once])
    links = Confirmed(confirmed, one_list=rows.one_list)
    return np.column_stack(
        [
            evidence,
            links.evidence(rows.keys),
            *(rivals.evidence(places[:, side], ranked) for side in (0, 1)),
        ]
    )


def _within(table: _Table, index: Index, limit: int) -> Iterator[tuple[str, str]]:
    """Each candidate pair of one list once, however many of its two records found it.

    That takes remembering what every record found, about 80 bytes for each.
    """
    limit = min(limit, len(table))
    found = np.full((len(table), limit), -1, dtype=np.int32)
    # One more than asked for, since a record finds itself.
    for at, (key, several) in enumerate(index.candidates_many(table, limit + 1)):
        others = [c.id for c in several if c.id != key][:limit]
        places = [table.find(other)[0] for other in others]
        found[at, : len(places)] = places
        for place, other in zip(places, others, strict=True):
            if place > at or at not in found[place]:
                yield min(key, other), max(key, other)


def _compare(
    comparer: Comparer,
    links: Confirmed,
    ours: _Table,
    theirs: _Table,
    candidates: Iterator[tuple[str, str]],
) -> Iterator[tuple[Ints, Floats]]:
    """Evidence for the candidates, a batch at a time, with where each record sits."""

    # Between two lists a left record's pairs arrive together; within one they do not.
    @lru_cache(maxsize=_PROFILES if ours is theirs else 1)
    def left(key: str) -> tuple[int, Profile]:
        place, row = ours.find(key)
        return place, comparer.left(row)

    @lru_cache(maxsize=_PROFILES)
    def right(key: str) -> tuple[int, Profile]:
        place, row = theirs.find(key)
        return place, comparer.right(row)

    while keys := [*islice(candidates, _BATCH)]:
        batch = [(left(a), right(b)) for a, b in keys]
        places = np.array([(a[0], b[0]) for a, b in batch], dtype=np.int64)
        evidence = comparer.evidence((a[1], b[1]) for a, b in batch)
        yield places, np.column_stack([evidence, links.evidence(keys)])


class _Table:
    """One list on disk, so that it can be read again, in any order, without being held.

    SQLite's unnamed database is a temporary file that it deletes itself, and that it only
    writes to once the list outgrows its cache.
    """

    def __init__(self, rows: Iterable[Row], side: str, name: str = "") -> None:
        self._side = side
        self._name = name or f"the {side} list"
        self._size = 0
        self._db = sqlite3.connect("")
        self._db.execute(
            "CREATE TABLE rows (place INTEGER PRIMARY KEY, id TEXT UNIQUE, fields)"
        )
        try:
            for row in rows:
                self._insert(row)
        except BaseException:
            self.close()
            raise

    def _insert(self, row: Row) -> None:
        values = self._size, row.id, json.dumps(dict(row.fields))
        try:
            self._db.execute("INSERT INTO rows VALUES (?, ?, ?)", values)
        except sqlite3.IntegrityError as error:
            raise ValueError(
                f"identifier {row.id!r} is used by more than one row of {self._name}"
            ) from error
        self._size += 1

    def require(self, schema: Schema) -> None:
        """Refuse a list whose title is missing: it would otherwise just match nothing."""
        titles = (getattr(f, self._side) for f in schema.paired if f.role is Role.TITLE)
        missing = set(titles)
        for row in self:
            missing -= row.fields.keys()
            if not missing:
                return
        raise ValueError(
            f"{self._name} has no column {min(missing)!r}, which names its records; "
            f"its first row has {sorted(next(iter(self)).fields)}"
        )

    def close(self) -> None:
        self._db.close()

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[Row]:
        return self._every(1)

    def sample(self) -> Iterator[Row]:
        """Rows spread evenly over the list, which may well be sorted."""
        return self._every(self._size // _SAMPLE + 1)

    def _every(self, step: int) -> Iterator[Row]:
        found = self._db.execute(
            "SELECT id, fields FROM rows WHERE place % ? = 0 ORDER BY place", (step,)
        )
        return (Row(key, json.loads(fields)) for key, fields in found)

    def find(self, key: str) -> tuple[int, Row]:
        place, fields = self._db.execute(
            "SELECT place, fields FROM rows WHERE id = ?", (key,)
        ).fetchone()
        return place, Row(key, json.loads(fields))

    def at(self, place: int) -> str:
        return self.row(place).id

    def row(self, place: int) -> Row:
        key, fields = self._db.execute(
            "SELECT id, fields FROM rows WHERE place = ?", (int(place),)
        ).fetchone()
        return Row(key, json.loads(fields))


class _Compared:
    """Compared pairs on disk, and in memory only what each record's best rivals scored.

    ``rights`` is 0 for one list, whose records are on both sides. ``shift`` turns places in
    the lists into numbers that two lists do not share.
    """

    def __init__(self, directory: Path, width: int, lefts: int, rights: int) -> None:
        self._width = width
        self.shift = np.array([0, lefts if rights else 0], dtype=np.int64)
        self._rivals = Rivals(lefts + rights)
        self._files = directory / "places", directory / "evidence"
        for file in self._files:
            file.touch()

    def add(self, places: Ints, evidence: Floats) -> None:
        with self._files[0].open("ab") as out:
            places.tofile(out)
        with self._files[1].open("ab") as out:
            evidence.tofile(out)
        for records in (places + self.shift).T:
            self._rivals.add(records, evidence[:, _RANKED_AT])

    def batches(self) -> Iterator[tuple[int, Ints, Floats]]:
        """Every pair in order, now that all rivals are known: start, places, evidence."""
        start = 0
        while len(places := self._places(start, _BATCH)):
            yield start, places, self._with_rivalry(start, places)
            start += len(places)

    def one(self, place: int) -> Floats:
        return self._with_rivalry(place, self._places(place, 1))[0]

    def _places(self, start: int, count: int) -> Ints:
        found = np.fromfile(self._files[0], np.int64, 2 * count, offset=16 * start)
        return found.reshape(-1, 2)

    def _with_rivalry(self, start: int, places: Ints) -> Floats:
        evidence = np.fromfile(
            self._files[1],
            np.float32,
            len(places) * self._width,
            offset=4 * start * self._width,
        ).reshape(-1, self._width)
        ranked = evidence[:, _RANKED_AT]
        return np.column_stack(
            [evidence]
            + [
                self._rivals.evidence(records, ranked)
                for records in (places + self.shift).T
            ]
        )
