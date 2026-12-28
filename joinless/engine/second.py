# SPDX-License-Identifier: MIT
"""A second look at doubtful pairs, by a reader too slow to be shown every pair (RFC-0006).

The reader sees two records and nothing else. What it says is therefore weighed together
with what the first look saw: its own probability, the other candidates of both records, and
the links already confirmed. A small logistic regression does the weighing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self

import numpy as np
from numpy.typing import NDArray

from joinless.engine.compare import Ints
from joinless.engine.decide import Policy
from joinless.engine.model import Doubles
from joinless.engine.types import Row

Flags = NDArray[np.bool_]

READER = "reader: log-odds"

EVIDENCE: tuple[str, ...] = (
    "first look: log-odds",
    READER,
    "not read",
    "lead over the left record's best rival",
    "lead over the right record's best rival",
    "smaller lead",
    "left record has another confirmed link",
    "right record has another confirmed link",
)

_FEWEST = 5  # one for each fifth of the pairs, which are held out in turn
_LEADS = slice(3, 6)  # the columns that compare a pair with its rivals
_FURTHEST = 8.0  # a lead beyond this says no more
_NO_RIVAL = -9.0  # below any score a rival can have


class Reader(Protocol):
    """Reads both records of a pair and says how strongly they seem the same entity."""

    def margins(self, pairs: Sequence[tuple[Row, Row]], /) -> Sequence[float]:
        """Log-odds, one per pair and in order: not calibrated, but always on one scale.

        All pairs come in one call, with rows fetched as they are looked at. NaN stands for
        a pair that could not be read.
        """


@dataclass(frozen=True, slots=True)
class SecondLook:
    """Which pairs to have read, and how to weigh the answer.

    ``weights`` has one number per name in ``EVIDENCE``, then the constant. A pair is read if
    its first probability lies inside ``band`` and it is among the ``reads`` likeliest such
    pairs of its left record, or, in one list, of either of its records.

    ``places`` numbers the two records of each pair. A number stands for one record: two
    lists must not share any, and no pair may come twice.
    """

    weights: tuple[float, ...]
    policy: Policy
    band: tuple[float, float]
    reads: int
    question: str = ""  # a name for what the reader was asked, to ask the same again

    def __post_init__(self) -> None:
        if len(self.weights) != len(EVIDENCE) + 1 or not all(
            map(math.isfinite, self.weights)
        ):
            raise ValueError(f"a second look needs {len(EVIDENCE) + 1} finite weights")
        _require(self.band, self.reads)

    @classmethod
    def from_json(cls, found: Mapping[str, Any]) -> Self:
        return cls(
            tuple(found["weights"]),
            Policy(**found["policy"]),
            tuple(found["band"]),
            found["reads"],
            found["question"],
        )

    def wants(self, places: Ints, chances: Doubles, *, one_list: bool) -> Flags:
        return _wanted(places, chances, self.band, self.reads, one_list)

    def probability(
        self, places: Ints, chances: Doubles, margins: Doubles, known: Flags
    ) -> Doubles:
        """The final probability. ``margins`` is NaN where a pair was not read."""
        second = chances.copy()
        near = chances > self.band[0]
        found = evidence(places[near], chances[near], margins[near], known[near])
        lean = found @ np.array(self.weights[:-1]) + self.weights[-1]
        second[near] = np.exp(-np.logaddexp(0, -lean))
        return second


def learn(
    places: Ints,
    views: Sequence[tuple[Doubles, Flags]],
    labels: NDArray[Any],
    groups: Sequence[Any],
    read: Callable[[Ints], Sequence[float]],
    choose: Callable[[Doubles, NDArray[Any]], Policy],
    *,
    band: tuple[float, float],
    reads: int,
    one_list: bool,
    rivals: bool = True,
    question: str = "",
    worth: float = 1.0,
) -> SecondLook:
    """Fit the weights and choose the policy, each on answers given without the pair's label.

    A view is one state of knowledge about the same pairs: their first probabilities, from
    models that never saw them, and which records have another confirmed link. ``read`` is
    asked once, for the numbers of the pairs that any view wants read. Without ``rivals`` a
    pair is weighed alone, whatever else its records are paired with. ``worth`` is how many
    pairs a match counts for.
    """
    from joinless.engine.fit import fit_weights, shifted

    _require(band, reads)
    wanted = [_wanted(places, chances, band, reads, one_list) for chances, _ in views]
    margins = np.full(len(places), np.nan)
    either = np.flatnonzero(np.any(wanted, axis=0))
    margins[either] = read(either)
    near = [chances > band[0] for chances, _ in views]
    found = [
        evidence(places[n], chances[n], np.where(w, margins, np.nan)[n], known[n])
        for (chances, known), w, n in zip(views, wanted, near, strict=True)
    ]
    if not rivals:
        for each in found:  # a column that never varies is given no weight
            each[:, _LEADS] = 0
    counted = np.concatenate(near)
    truth = np.concatenate([labels] * len(views))
    matches = int(truth[counted].sum())
    others = int(counted.sum()) - matches
    if min(matches, others) < _FEWEST:
        raise ValueError(
            f"to learn how far to trust a reader takes {_FEWEST} matches and {_FEWEST} "
            f"non-matches likelier than {band[0]} without it, and the labels hold "
            f"{matches} and {others}: label more pairs that look alike, or do without it"
        )
    held_out = np.concatenate([chances for chances, _ in views])
    weights, unseen = fit_weights(
        np.vstack(found),
        truth[counted],
        groups=np.concatenate([np.asarray(groups)] * len(views))[counted],
    )
    weights[-1] += math.log(worth)
    held_out[counted] = shifted(unseen, worth)
    return SecondLook(
        tuple(weights.tolist()), choose(held_out, truth), band, reads, question
    )


def evidence(places: Ints, chances: Doubles, margins: Doubles, known: Flags) -> Doubles:
    """One row per pair, in the order of ``EVIDENCE``.

    Rivals are compared by a provisional score, since the final one depends on them.
    """
    sure = np.clip(chances, 1e-4, 1 - 1e-4)
    first = np.log(sure / (1 - sure))
    unread = np.isnan(margins)
    score = np.where(
        unread, first - (first <= 0), 0.5 * first + 1.2 * (np.nan_to_num(margins) - 1)
    )
    # Over both columns at once, since in one list a record may stand in either.
    rival = _best_rival(places.T.ravel(), np.tile(score, 2)).reshape(2, -1)
    leads = np.clip(score - rival, -_FURTHEST, _FURTHEST)
    return np.column_stack(
        [
            first,
            np.where(unread, np.where(first > 0, 3.0, -5.0), margins),
            unread,
            *leads,
            np.minimum(*leads),
            known,
        ]
    )


def _best_rival(record: Ints, score: Doubles) -> Doubles:
    """For each pair, the best score among the other pairs of its record."""
    order, rank = _ranked(record, score, record)
    best = np.full(len(record), _NO_RIVAL)
    ahead = np.flatnonzero(rank > 0)
    # Ranked, a record's pairs are neighbours: its best is `rank` places back.
    best[order[ahead]] = score[order[ahead - rank[ahead]]]
    second = np.flatnonzero(rank == 1)
    best[order[second - 1]] = score[order[second]]
    return best


def _wanted(
    places: Ints,
    chances: Doubles,
    band: tuple[float, float],
    reads: int,
    one_list: bool,
) -> Flags:
    inside = np.flatnonzero((chances > band[0]) & (chances < band[1]))
    ours, theirs = places[inside].T
    if one_list:
        ours, theirs = np.append(ours, theirs), np.append(theirs, ours)
        inside = np.tile(inside, 2)
    # Of equally likely pairs the other record decides, not the order they came in.
    order, rank = _ranked(ours, chances[inside], theirs)
    wanted = np.zeros(len(chances), dtype=bool)
    wanted[inside[order[rank < reads]]] = True
    return wanted


def _ranked(record: Ints, score: Doubles, other: Ints) -> tuple[Ints, Ints]:
    """An order that puts a record's pairs together, best first, and each one's rank."""
    order = np.lexsort((other, -score, record))
    grouped = record[order]
    return order, np.arange(len(order)) - np.searchsorted(grouped, grouped)


def _require(band: tuple[float, float], reads: int) -> None:
    if not 0 <= band[0] < band[1] <= 1 or reads < 1:
        raise ValueError(
            "a second look needs a band between two probabilities, and at least one read "
            f"for each record: {band} and {reads} given"
        )
