# SPDX-License-Identifier: MIT
"""The three-answer rule: where `match`, `unsure` and `non-match` begin."""

from __future__ import annotations

import math

import numpy as np
import pytest

from joinless.engine import Decision
from joinless.engine.thresholds import Thresholds


def _precision_of_matches(t: Thresholds, p: np.ndarray, y: np.ndarray) -> float:
    answered = p >= t.high
    return float(y[answered].mean())


def _precision_of_non_matches(t: Thresholds, p: np.ndarray, y: np.ndarray) -> float:
    answered = p < t.low
    return float((1 - y[answered]).mean())


def _overlapping_scores() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.beta(2, 5, 400), rng.beta(5, 2, 200)])
    y = np.concatenate([np.zeros(400, dtype=int), np.ones(200, dtype=int)])
    return p, y


def test_answered_matches_and_non_matches_each_reach_the_target_precision() -> None:
    p, y = _overlapping_scores()
    t = Thresholds.fit(p, y, target_precision=0.95)

    assert _precision_of_matches(t, p, y) >= 0.95
    assert _precision_of_non_matches(t, p, y) >= 0.95
    assert t.low < t.high


def test_a_stricter_target_widens_the_unsure_band() -> None:
    p, y = _overlapping_scores()
    loose = Thresholds.fit(p, y, target_precision=0.9)
    strict = Thresholds.fit(p, y, target_precision=0.99)
    assert strict.high >= loose.high
    assert strict.low <= loose.low


def test_the_forced_threshold_maximises_f1_on_the_scores_it_was_fitted_on() -> None:
    p = np.array([0.1, 0.2, 0.35, 0.4, 0.6, 0.8, 0.9])
    y = np.array([0, 0, 1, 0, 1, 1, 1])
    assert Thresholds.fit(p, y).forced == pytest.approx(0.35)


def test_decisions_follow_the_band_and_say_why() -> None:
    t = Thresholds(forced=0.5, low=0.2, high=0.8, target_precision=0.98)
    assert t.decide(0.9) == (Decision.MATCH, "p >= t_hi (0.800)")
    assert t.decide(0.8)[0] is Decision.MATCH
    assert t.decide(0.5) == (Decision.UNSURE, "t_lo (0.200) <= p < t_hi (0.800)")
    assert t.decide(0.1) == (Decision.NON_MATCH, "p < t_lo (0.200)")


def test_when_no_threshold_reaches_the_target_nothing_is_answered_as_a_match() -> None:
    p = np.array([0.5, 0.5, 0.5, 0.5])
    y = np.array([1, 0, 1, 0])
    t = Thresholds.fit(p, y, target_precision=0.98)
    assert math.isinf(t.high)
    assert t.low == 0.0
    assert t.decide(0.5)[0] is Decision.UNSURE


def test_perfectly_separated_scores_leave_no_unsure_band() -> None:
    p = np.array([0.0, 0.1, 0.9, 1.0])
    y = np.array([0, 0, 1, 1])
    t = Thresholds.fit(p, y)
    assert t.low <= t.high
    assert [t.decide(v)[0] for v in p] == [
        Decision.NON_MATCH,
        Decision.NON_MATCH,
        Decision.MATCH,
        Decision.MATCH,
    ]


def test_scores_with_one_label_only_cannot_be_fitted() -> None:
    with pytest.raises(ValueError, match="both"):
        Thresholds.fit(np.array([0.1, 0.2]), np.array([1, 1]))


def test_a_confident_answer_never_contradicts_the_forced_label() -> None:
    # Negatives crowd the middle, so the non-match band alone would reach above the
    # max-F1 cut; a pair answered non-match must still carry the forced label 0.
    rng = np.random.default_rng(3)
    p = np.concatenate([rng.uniform(0.0, 0.6, 400), rng.uniform(0.3, 1.0, 40)])
    y = np.concatenate([np.zeros(400, dtype=int), np.ones(40, dtype=int)])
    for target in (0.5, 0.8, 0.9, 0.98):
        t = Thresholds.fit(p, y, target_precision=target)
        assert t.low <= t.forced <= t.high
        for q in np.linspace(0.0, 1.0, 201):
            decision, _ = t.decide(float(q))
            forced = q >= t.forced
            assert not (decision is Decision.MATCH and not forced)
            assert not (decision is Decision.NON_MATCH and forced)
