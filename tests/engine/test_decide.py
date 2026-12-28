# SPDX-License-Identifier: MIT
"""Decisions: match, unsure or no match, each with a reason a person can read."""

from __future__ import annotations

import numpy as np
import pytest

from joinless.engine.decide import Policy
from joinless.engine.types import Decision

POLICY = Policy(match_at=0.8, unsure_from=0.3, margin=0.1)


@pytest.mark.parametrize(
    ("probability", "decision", "reason"),
    [
        (0.8, Decision.MATCH, "80% likely to be the same"),
        (0.9999, Decision.MATCH, "over 99% likely to be the same"),
        (
            0.79,
            Decision.UNSURE,
            "79% likely to be the same: not enough evidence either way",
        ),
        (
            0.3,
            Decision.UNSURE,
            "30% likely to be the same: not enough evidence either way",
        ),
        (0.29, Decision.NO_MATCH, "29% likely to be the same"),
        (0.0001, Decision.NO_MATCH, "under 1% likely to be the same"),
    ],
)
def test_a_pair_alone_is_judged_on_its_probability(
    probability: float, decision: Decision, reason: str
) -> None:
    assert POLICY.decide(probability) == (decision, reason)


def test_a_close_rival_makes_a_strong_pair_unsure() -> None:
    assert POLICY.decide(0.95, 0.5).decision is Decision.MATCH
    verdict = POLICY.decide(0.95, 0.9)
    assert verdict.decision is Decision.UNSURE
    assert "another candidate for the same record is 90% likely" in verdict.reason


def test_a_rival_does_not_rescue_an_unlikely_pair() -> None:
    assert POLICY.decide(0.1, 0.1).decision is Decision.NO_MATCH


def test_a_displaced_pair_is_no_match_unless_it_was_close() -> None:
    verdict = POLICY.decide(0.85, 0.99, displaced=True)
    assert verdict.decision is Decision.NO_MATCH
    assert "went to a candidate that is over 99% likely" in verdict.reason
    assert POLICY.decide(0.85, 0.9, displaced=True).decision is Decision.UNSURE


def test_a_displaced_pair_likelier_than_its_winner_is_left_to_a_person() -> None:
    verdict = POLICY.decide(0.95, 0.5, displaced=True)
    assert verdict.decision is Decision.UNSURE
    assert "its records fit better elsewhere" in verdict.reason


def test_two_equal_candidates_are_never_told_apart_by_chance() -> None:
    policy = Policy(0.5, 0.5)
    assert policy.decide(0.9, 0.9).decision is Decision.UNSURE
    assert policy.decide(0.9, 0.9, displaced=True).decision is Decision.UNSURE


@pytest.mark.parametrize(
    "values", [(0.5, 0.6), (1.1, 0.5), (0.5, -0.1), (0.5, 0.5, 2.0)]
)
def test_a_policy_that_makes_no_sense_is_refused(values: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match=r"policy needs|margin is"):
        Policy(*values)  # type: ignore[arg-type]


CHANCES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
LABELS = [1, 1, 1, 0, 1, 0, 0, 1, 0, 0]


def test_the_best_f1_uses_one_threshold() -> None:
    policy = Policy.for_f1(CHANCES, LABELS, margin=0.2)
    assert policy.match_at == policy.unsure_from == pytest.approx(0.45)
    assert policy.margin == 0.2


def test_rarer_matches_call_for_a_higher_threshold() -> None:
    # Above 0.5 three matches of four; above 0.8 two of two.
    chances, truth = [0.9, 0.85, 0.7, 0.6, 0.2], [1, 1, 0, 1, 0]
    assert Policy.for_f1(chances, truth).match_at < 0.6
    assert Policy.for_f1(chances, truth, worth=0.1).match_at > 0.7
    strict = [
        Policy.for_precision(chances, truth, 0.7, worth=worth).match_at
        for worth in (1.0, 0.1)
    ]
    assert strict[0] < 0.6
    assert strict[1] > 0.7


def test_a_precision_target_sets_both_ends_of_the_band() -> None:
    policy = Policy.for_precision(CHANCES, LABELS, 0.95, one_to_one=False)
    assert policy.match_at == pytest.approx(0.65)
    assert policy.unsure_from == pytest.approx(0.15)
    assert not policy.one_to_one
    looser = Policy.for_precision(CHANCES, LABELS, 0.8)
    assert looser.match_at == looser.unsure_from == pytest.approx(0.45)


def test_a_threshold_never_splits_equal_probabilities() -> None:
    with pytest.raises(ValueError, match=r"no threshold reaches a precision of 90\.0%"):
        Policy.for_precision([0.7, 0.7, 0.7], [1, 1, 0], 0.9)


def test_no_labelled_match_means_no_threshold() -> None:
    with pytest.raises(ValueError, match="at least one labelled match"):
        Policy.for_f1([0.5], [0])


def test_confident_answers_keep_the_promise_on_new_pairs() -> None:
    rng = np.random.default_rng(0)
    chances = rng.random((2, 5000))
    labels = rng.random((2, 5000)) < chances
    policy = Policy.for_precision(chances[0], labels[0], 0.95)
    decided = np.array([policy.decide(p).decision for p in chances[1]])
    assert labels[1][decided == Decision.MATCH].mean() > 0.93
    missed = labels[1][decided == Decision.NO_MATCH].sum() / labels[1].sum()
    assert missed < 0.07
