# SPDX-License-Identifier: MIT
"""Fitting from labels: honest probabilities, and a clear refusal when it cannot be done."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from numpy.typing import NDArray

from joinless.engine.decide import Policy
from joinless.engine.fit import Fitted, fit, smoothed

NAMES = ["signal", "noise"]


def sample(size: int, seed: int = 0) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """The chance of a match rises smoothly with the first column, so it can be checked."""
    rng = np.random.default_rng(seed)
    evidence = rng.normal(size=(size, 2)).astype(np.float32)
    chance = 1 / (1 + np.exp(-2 * evidence[:, 0]))
    return evidence, (rng.random(size) < chance).astype(np.int64)


def quick(size: int, **options: object) -> Fitted:
    evidence, labels = sample(size)
    return fit(evidence, labels, NAMES, rounds=30, leaves=4, seeds=2, **options)  # type: ignore[arg-type]


# The smaller sample is calibrated by a logistic curve and the larger by a free one.
@pytest.mark.parametrize("size", [1000, 6000])
def test_of_pairs_given_one_probability_about_that_share_match(size: int) -> None:
    fitted = quick(size)
    evidence, labels = sample(6000, seed=1)
    chance = fitted.model.probability(evidence)
    for low in (0.0, 0.2, 0.4, 0.6, 0.8):
        band = (chance >= low) & (chance < low + 0.2)
        assert labels[band].mean() == pytest.approx(chance[band].mean(), abs=0.09)


@pytest.mark.parametrize("size", [1000, 6000])
def test_no_answer_is_ever_certain_and_stronger_evidence_still_ranks_higher(
    size: int,
) -> None:
    curve = quick(size).model.calibration
    chance = curve(np.array([-50.0, 0.0, 50.0]))
    assert 0 < chance[0] < chance[1] < chance[2] < 1


def test_separable_labels_do_not_break_the_calibration() -> None:
    evidence, _ = sample(400)
    labels = (evidence[:, 0] > 1).astype(np.int64)
    held_out = fit(evidence, labels, NAMES, rounds=50, leaves=4, seeds=1).held_out
    assert held_out[labels == 1].min() > held_out[labels == 0].mean()
    assert np.isfinite(held_out).all()


def test_held_out_probabilities_are_blind_to_the_pair_they_score() -> None:
    rng = np.random.default_rng(0)
    evidence = rng.normal(size=(600, 2)).astype(np.float32)
    labels = rng.integers(0, 2, 600)  # nothing to learn, only to memorise
    fitted = fit(evidence, labels, NAMES, rounds=100, seeds=1)
    own = fitted.model.raw(evidence)
    assert np.corrcoef(own, labels)[0, 1] > 0.4
    assert abs(np.corrcoef(fitted.held_out, labels)[0, 1]) < 0.15


def test_pairs_of_one_group_are_held_out_together() -> None:
    # Each group has its own value and its own answer: only a leak can predict it.
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(100), 10)
    evidence = np.repeat(rng.normal(size=(100, 2)), 10, axis=0).astype(np.float32)
    labels = np.repeat(rng.integers(0, 2, 100), 10)
    options = {"rounds": 100, "seeds": 1}
    leaky = fit(evidence, labels, NAMES, **options).held_out  # type: ignore[arg-type]
    honest = fit(
        evidence,
        labels,
        NAMES,
        groups=[str(g) for g in group],
        **options,  # type: ignore[arg-type]
    ).held_out
    assert np.corrcoef(leaky, labels)[0, 1] > 0.9
    assert abs(np.corrcoef(honest, labels)[0, 1]) < 0.4


def test_the_same_data_gives_the_same_model() -> None:
    assert quick(500).model.to_json() == quick(500).model.to_json()


def test_too_few_examples_are_refused() -> None:
    evidence, _ = sample(20)
    with pytest.raises(ValueError, match="at least 5 matches"):
        fit(evidence, [1] * 4 + [0] * 16, NAMES)


def test_no_examples_at_all_are_named_as_such() -> None:
    with pytest.raises(ValueError, match="none were given"):
        fit(np.empty((0, 2)), [], NAMES)


def test_trees_too_large_to_run_are_refused_before_fitting() -> None:
    evidence, labels = sample(50)
    with pytest.raises(ValueError, match="64 leaves"):
        fit(evidence, labels, NAMES, leaves=65)


def test_without_lightgbm_the_error_names_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    with pytest.raises(RuntimeError, match=r"joinless\[fit\]"):
        quick(100)


def test_one_odd_label_hardly_moves_a_smoothed_threshold() -> None:
    chances = np.linspace(0.01, 0.99, 100)
    truth = (chances > 0.5).astype(int)
    odd = truth.copy()
    odd[20] = 1  # one match among pairs that looked like nothing

    def cut(labels: np.ndarray) -> float:
        return Policy.for_f1(chances, smoothed(chances, labels)).match_at

    assert abs(cut(odd) - cut(truth)) < 0.1
    assert abs(cut(truth) - 0.5) < 0.05


def test_smoothing_leaves_alone_what_no_curve_explains() -> None:
    truth = np.array([1, 1, 0, 1, 0, 0])
    ruled_out = np.array([0.0, 0.9, 0.2, 0.8, 0.1, 0.0])
    found = smoothed(ruled_out, truth)
    assert (found[0], found[5]) == (1, 0)
    assert 0 < found[4] < found[2] < found[3] < found[1] < 1
    backwards = np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.7])
    assert smoothed(backwards, truth).tolist() == truth.tolist()
