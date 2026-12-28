# SPDX-License-Identifier: MIT
"""From a probability to ``match``, ``unsure`` or ``no match``, with a reason (RFC-0006)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from joinless.engine.types import Decision


class Verdict(NamedTuple):
    decision: Decision
    reason: str


@dataclass(frozen=True, slots=True)
class Policy:
    """Where the answers change.

    From ``match_at`` up is a match, below ``unsure_from`` is not, and between them a person
    decides. ``margin`` is how far apart two candidates for one record must be before one of
    them can be chosen; it applies only when ``one_to_one`` makes them compete.
    """

    match_at: float
    unsure_from: float
    margin: float = 0.0
    one_to_one: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.unsure_from <= self.match_at <= 1:
            raise ValueError("a policy needs 0 <= unsure_from <= match_at <= 1")
        if not 0 <= self.margin <= 1:
            raise ValueError("a margin is a difference of probabilities, from 0 to 1")

    def decide(
        self, probability: float, rival: float | None = None, *, displaced: bool = False
    ) -> Verdict:
        """Judge one pair. ``rival`` is the likeliest pair competing for one of its records,
        or, for a ``displaced`` pair, the one that took it."""
        likely = f"{_percent(probability)} likely to be the same"
        if probability < self.unsure_from:
            return Verdict(Decision.NO_MATCH, likely)
        if rival is not None:
            # A displaced pair can still be the likelier one, because the assignment weighs
            # every record at once. That is a conflict to look at, not a refusal.
            if displaced and rival < probability:
                return Verdict(
                    Decision.UNSURE,
                    f"{likely}, but its records fit better elsewhere, once every record "
                    "of the list is given its own partner",
                )
            lead = rival - probability if displaced else probability - rival
            if lead <= self.margin:
                return Verdict(
                    Decision.UNSURE,
                    f"{likely}, but another candidate for the same record is "
                    f"{_percent(rival)} likely: too close to separate",
                )
            if displaced:
                return Verdict(
                    Decision.NO_MATCH,
                    f"{likely}, but the record went to a candidate that is "
                    f"{_percent(rival)} likely",
                )
        if probability < self.match_at:
            return Verdict(Decision.UNSURE, f"{likely}: not enough evidence either way")
        return Verdict(Decision.MATCH, likely)

    @classmethod
    def for_f1(
        cls,
        probabilities: ArrayLike,
        labels: ArrayLike,
        *,
        worth: float = 1.0,
        **rest: Any,
    ) -> Self:
        """One threshold and no ``unsure``: the best F1 on held-out pairs.

        ``worth`` is how many pairs a match counts for, where the labels hold more or fewer
        matches than the lists will.
        """
        cut, found, answered, matches = _cuts(probabilities, labels, worth)
        best = cut[int(np.argmax(2 * found / (answered + matches)))]
        return cls(float(best), float(best), **rest)

    @classmethod
    def for_precision(
        cls,
        probabilities: ArrayLike,
        labels: ArrayLike,
        target: float,
        *,
        worth: float = 1.0,
        **rest: Any,
    ) -> Self:
        """The narrowest ``unsure`` band that keeps confident answers this good.

        On the held-out pairs given, at least ``target`` of the pairs answered ``match`` are
        matches, and at most ``1 - target`` of all matches are answered ``no match``. A
        target nothing reaches is refused rather than approximated.
        """
        cut, found, answered, matches = _cuts(probabilities, labels, worth)
        precise = np.flatnonzero(found >= target * answered)
        if not len(precise):
            raise ValueError(
                f"no threshold reaches a precision of {target:.1%} on these pairs"
            )
        match_at = float(cut[precise[-1]])
        keeps_enough = float(cut[int(np.argmax(found >= target * matches))])
        return cls(match_at, min(keeps_enough, match_at), **rest)


def _percent(probability: float) -> str:
    if probability >= 0.99:
        return "over 99%"
    return "under 1%" if probability < 0.01 else f"{probability:.0%}"


def _cuts(
    probabilities: ArrayLike, labels: ArrayLike, worth: float
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], float]:
    """Every threshold that separates two scores, the matches and pairs it lets through.

    A label may also be a chance of being a match, which then counts as that much of one.
    """
    scores, truth = (
        np.asarray(probabilities, dtype=float),
        np.asarray(labels, dtype=float),
    )
    if not truth.any():
        raise ValueError("choosing a threshold needs at least one labelled match")
    order = np.argsort(-scores, kind="stable")
    truth = truth[order]
    scores, found = scores[order], np.cumsum(worth * truth)
    answered = found + np.cumsum(1 - truth)
    last = np.append(np.flatnonzero(scores[:-1] > scores[1:]), len(scores) - 1)
    below = np.append(scores[last[:-1] + 1], scores[-1])
    return (scores[last] + below) / 2, found[last], answered[last], float(found[-1])
