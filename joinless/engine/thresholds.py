# SPDX-License-Identifier: MIT
"""Three answers from one calibrated probability.

Thresholds are fitted on validation pairs and never on test pairs (ADR-0011). The rule:

- ``forced``: the threshold that maximises F1 of ``p >= t`` on validation. It gives a
  two-way label for benchmarks that have no "unsure".
- ``high`` (``t_hi``): the smallest ``t`` such that, on validation, the pairs with
  ``p >= t`` are true matches at least ``target_precision`` of the time. If none
  reaches it, ``t_hi`` is infinite and nothing is answered ``match``.
- ``low`` (``t_lo``): the largest ``t`` such that, on validation, the pairs with
  ``p < t`` are true non-matches at least ``target_precision`` of the time. If none
  reaches it, ``t_lo`` is 0 and nothing is answered ``non-match``.
- ``t_lo`` is then capped at ``t_hi``, so the bands never overlap.

``p >= t_hi`` is ``match``, ``p < t_lo`` is ``non-match`` and anything between is
``unsure``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np


class Decision(StrEnum):
    MATCH = "match"
    NON_MATCH = "non-match"
    UNSURE = "unsure"


@dataclass(frozen=True)
class Thresholds:
    forced: float
    low: float
    high: float
    target_precision: float

    def decide(self, probability: float) -> tuple[Decision, str]:
        """The answer for one probability, with the band that produced it."""
        if probability >= self.high:
            return Decision.MATCH, f"p >= t_hi ({self.high:.3f})"
        if probability < self.low:
            return Decision.NON_MATCH, f"p < t_lo ({self.low:.3f})"
        return Decision.UNSURE, f"t_lo ({self.low:.3f}) <= p < t_hi ({self.high:.3f})"

    @classmethod
    def fit(
        cls,
        probabilities: np.ndarray[Any, Any],
        labels: np.ndarray[Any, Any],
        target_precision: float = 0.98,
    ) -> Thresholds:
        p = np.asarray(probabilities, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        positives = int(y.sum())
        if positives in (0, len(y)):
            raise ValueError("thresholds need both matches and non-matches to fit")
        order = np.argsort(p, kind="stable")
        ordered = p[order]
        positives_below = np.concatenate([[0], np.cumsum(y[order])])
        # Candidate cuts are the observed probabilities; at cut c, `below` pairs have
        # p < c and the rest are answered as matches.
        cuts = np.unique(p)
        below = np.searchsorted(ordered, cuts, side="left")
        above = len(y) - below
        true_matches = positives - positives_below[below]
        f1 = 2 * true_matches / (above + positives)
        forced = float(cuts[::-1][int(np.argmax(f1[::-1]))])

        precise = true_matches / above >= target_precision
        high = float(cuts[precise].min()) if precise.any() else math.inf

        low_cuts = np.append(cuts, math.inf)
        below = np.searchsorted(ordered, low_cuts, side="left")
        true_non_matches = below - positives_below[below]
        good = (below > 0) & (true_non_matches >= target_precision * below)
        low = float(low_cuts[good].max()) if good.any() else 0.0
        # A confident answer must agree with the forced label, so the forced cut sits
        # inside the unsure band; narrowing a band only raises its precision.
        return cls(
            forced=forced,
            low=min(low, high, forced),
            high=max(high, forced),
            target_precision=target_precision,
        )
