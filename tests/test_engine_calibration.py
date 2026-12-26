# SPDX-License-Identifier: MIT
"""Calibration: from a classifier's score to a probability a person can read."""

from __future__ import annotations

import numpy as np
import pytest

from joinless.engine.calibration import Calibrator


def _scores(n: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    raw = np.clip(rng.normal(0.25 + 0.5 * y, 0.15), 0, 1)
    return raw, y


def test_every_probability_rests_on_at_least_the_minimum_number_of_pairs() -> None:
    raw, y = _scores()
    calibrator = Calibrator(min_points=40).fit(raw, y)
    p = calibrator.predict(raw)
    _, support = np.unique(p, return_counts=True)
    assert support.min() >= 40


def test_a_higher_score_never_gets_a_lower_probability() -> None:
    raw, y = _scores()
    calibrator = Calibrator(min_points=10).fit(raw, y)
    grid = np.linspace(-0.5, 1.5, 500)
    p = calibrator.predict(grid)
    assert np.all(np.diff(p) >= 0)
    assert p.min() >= 0 and p.max() <= 1


def test_a_probability_is_the_match_rate_of_the_pairs_it_was_fitted_on() -> None:
    raw, y = _scores()
    p = Calibrator(min_points=40).fit(raw, y).predict(raw)
    for value in np.unique(p):
        # Between two steps the map is interpolated, so only scores on a step's
        # plateau carry its value exactly; their match rate is that value.
        assert y[p == value].mean() == pytest.approx(value)
    assert y.mean() == pytest.approx(p.mean())


def test_two_lone_pairs_between_certain_ones_do_not_make_a_step_of_their_own() -> None:
    raw = np.concatenate(
        [np.linspace(0, 0.4, 300), [0.5, 0.51], np.linspace(0.6, 1, 60)]
    )
    y = np.concatenate([np.zeros(300), [1, 0], np.ones(60)]).astype(int)
    p = Calibrator(min_points=10).fit(raw, y).predict(np.array([0.505]))
    unconstrained = Calibrator(min_points=1).fit(raw, y).predict(np.array([0.505]))
    assert unconstrained[0] == pytest.approx(0.5)
    assert p[0] != pytest.approx(0.5)


def test_a_minimum_larger_than_the_data_gives_one_probability() -> None:
    raw, y = _scores(n=30)
    p = Calibrator(min_points=100).fit(raw, y).predict(raw)
    assert np.unique(p).tolist() == [pytest.approx(y.mean())]


def test_the_minimum_must_be_at_least_one() -> None:
    with pytest.raises(ValueError, match="min_points"):
        Calibrator(min_points=0)


def test_an_unfitted_calibrator_refuses_to_predict() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        Calibrator().predict(np.zeros(3))
