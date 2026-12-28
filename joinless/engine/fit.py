# SPDX-License-Identifier: MIT
"""Fit a :class:`~joinless.engine.model.TreeModel` from labelled evidence (RFC-0006).

Only this module needs LightGBM, and only when it is called. Every probability used to
calibrate, or handed back for choosing thresholds, comes from a model that did not see the
pair it scores; one that did would look far more certain than it is.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from joinless.engine.model import MAX_LEAVES, Calibration, Doubles, Tree, TreeModel

# Below this many examples of the rarer answer, a free-form curve fits noise and a
# two-parameter one is the safer calibration.
_ENOUGH_FOR_ISOTONIC = 1000

_PARAMETERS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.03,
    "min_child_samples": 15,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 1.0,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


class Fitted(NamedTuple):
    """The model, and each training pair's probability from models that never saw it."""

    model: TreeModel
    held_out: Doubles


def fit(
    evidence: NDArray[Any],
    labels: Sequence[int] | NDArray[Any],
    names: Sequence[str],
    *,
    groups: Sequence[str] | Sequence[int] | None = None,
    rounds: int = 500,
    leaves: int = 31,
    seeds: int = 3,
    folds: int = 5,
    threads: int = 1,
    worth: float = 1.0,
) -> Fitted:
    """Fit on every pair. Pairs that share a value in ``groups`` are held out together.

    The probabilities are for lists where a match is ``worth`` times as common as here.
    """
    if leaves > MAX_LEAVES:
        raise ValueError(f"a tree may have at most {MAX_LEAVES} leaves, not {leaves}")
    truth = np.asarray(labels, dtype=np.int64)
    if not len(truth):
        raise ValueError("fitting needs labelled pairs, and none were given")
    fold = _folds(
        truth, np.arange(len(truth)) if groups is None else np.asarray(groups), folds
    )
    parameters = {**_PARAMETERS, "num_leaves": leaves, "num_threads": threads}

    scores = np.empty(len(truth))
    for k in range(folds):
        seen, unseen = fold != k, fold == k
        trees = _boost(evidence[seen], truth[seen], parameters, rounds, seed=0)
        scores[unseen] = TreeModel(names, trees, _UNCALIBRATED).raw(evidence[unseen])

    found = _calibrate(scores, truth)
    calibration = Calibration(found.score, shifted(found.probability, worth).tolist())
    trees = [
        tree
        for seed in range(seeds)
        for tree in _boost(evidence, truth, parameters, rounds, seed=seed)
    ]
    return Fitted(TreeModel(names, trees, calibration, 1 / seeds), calibration(scores))


_UNCALIBRATED = Calibration([0.0], [0.5])


def _folds(truth: NDArray[Any], groups: NDArray[Any], folds: int) -> NDArray[Any]:
    """Deal the groups that hold a match, then the rest, so every fold gets its share."""
    _, group = np.unique(groups, return_inverse=True)
    holds_match = np.bincount(group, weights=truth) > 0
    if min(holds_match.sum(), (~holds_match).sum()) < folds:
        raise ValueError(
            f"need at least {folds} matches and {folds} non-matches to fit"
        )
    rng = np.random.default_rng(0)
    dealt = np.empty(len(holds_match), dtype=np.int64)
    for kind in (holds_match, ~holds_match):
        members = rng.permutation(np.flatnonzero(kind))
        dealt[members] = np.arange(len(members)) % folds
    return dealt[group]


def _boost(
    evidence: NDArray[Any],
    truth: NDArray[Any],
    parameters: dict[str, Any],
    rounds: int,
    seed: int,
) -> list[Tree]:
    try:
        import lightgbm
    except ImportError as error:
        raise RuntimeError(
            "fitting a model needs LightGBM, which the `fit` extra installs: "
            "pip install 'joinless[fit]'. Running a fitted model does not need it."
        ) from error
    booster = lightgbm.train(
        {**parameters, "seed": seed}, lightgbm.Dataset(evidence, truth), rounds
    )
    return trees_from(booster.model_to_string())


def trees_from(text: str) -> list[Tree]:
    """Read the trees out of LightGBM's own text format."""
    return [
        _tree(block) for block in text.split("\nend of trees")[0].split("\nTree=")[1:]
    ]


def _tree(block: str) -> Tree:
    found = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)

    def numbers(key: str, kind: type) -> list[Any]:
        return [kind(v) for v in found.get(key, "").split()]

    threshold = numbers("threshold", float)
    # Bit 1 sends missing values left, and bits 2 and 3 say what counts as missing: 2 is
    # NaN, 0 is nothing, in which case LightGBM reads a NaN as the number zero.
    nan_left = [
        bool(kind & 2) if kind >> 2 == 2 else edge >= 0
        for kind, edge in zip(numbers("decision_type", int), threshold, strict=True)
    ]
    return Tree(
        feature=numbers("split_feature", int),
        threshold=threshold,
        nan_left=nan_left,
        left=numbers("left_child", int),
        right=numbers("right_child", int),
        value=numbers("leaf_value", float),
    )


def _calibrate(scores: Doubles, truth: NDArray[Any]) -> Calibration:
    if min(truth.sum(), len(truth) - truth.sum()) >= _ENOUGH_FOR_ISOTONIC:
        return _isotonic(scores, truth)
    return _platt(scores, truth)


def _isotonic(scores: Doubles, truth: NDArray[Any]) -> Calibration:
    """The rising curve closest to the outcomes, joined between the middles of its steps."""
    order = np.argsort(scores, kind="stable")
    steps: list[tuple[float, float, float]] = []  # matches, pairs, summed score
    for score, match in zip(scores[order].tolist(), truth[order].tolist(), strict=True):
        step = (float(match), 1.0, score)
        while steps and steps[-1][0] * step[1] >= step[0] * steps[-1][1]:
            last = steps.pop()
            step = (last[0] + step[0], last[1] + step[1], last[2] + step[2])
        steps.append(step)
    # One more match and one more non-match per step: no finite sample proves 0% or 100%.
    probability = np.maximum.accumulate([(m + 1) / (n + 2) for m, n, _ in steps])
    middle = [s / n for _, n, s in steps]
    # Beyond the last evidence the curve keeps rising a little, so that two candidates past
    # that point still differ.
    return Calibration(
        [middle[0] - 10, *middle, middle[-1] + 10],
        [probability[0] / 10, *probability.tolist(), 1 - (1 - probability[-1]) / 10],
    )


def _platt(scores: Doubles, truth: NDArray[Any]) -> Calibration:
    """A logistic curve, with Platt's smoothed targets, stored as points on it."""
    matches = truth.sum()
    target = np.where(
        truth == 1, (matches + 1) / (matches + 2), 1 / (len(truth) - matches + 2)
    )
    weights = _logistic(np.column_stack([scores, np.ones(len(scores))]), target, 0.0)
    points = np.linspace(scores.min() - 10, scores.max() + 10, 1024)
    return Calibration(
        points.tolist(), _sigmoid(points * weights[0] + weights[1]).tolist()
    )


def shifted(chances: ArrayLike, worth: float) -> Doubles:
    """The chances, where a match is ``worth`` times as common beside the non-matches."""
    chances = np.asarray(chances, dtype=float)
    return np.asarray(worth * chances / (worth * chances + 1 - chances))


def smoothed(chances: Doubles, truth: NDArray[Any]) -> NDArray[Any]:
    """The labels, as a logistic curve through them says they should be.

    On a hundred pairs, a threshold chosen from the labels themselves hangs on two or three
    of them. A pair without a chance keeps its label: it was ruled out by other means.
    """
    given = chances > 0
    sure = np.clip(chances[given], 1e-6, 1 - 1e-6)
    score = np.log(sure / (1 - sure))
    likely = _platt(score, truth[given])(score)
    if likely[np.argmax(score)] <= likely[np.argmin(score)]:
        return truth  # the pairs contradict the chances, and no curve can mend that
    result = truth.astype(float)
    result[given] = likely
    return result


def fit_weights(
    evidence: Doubles,
    labels: NDArray[Any],
    *,
    groups: Sequence[Any] | NDArray[Any],
    folds: int = 5,
) -> tuple[Doubles, Doubles]:
    """A logistic regression: a weight per column, the constant last, and each pair's
    probability from weights fitted without its group."""
    fold = _folds(labels, np.asarray(groups), folds)
    held_out = np.empty(len(labels))
    for k in range(folds):
        weights = _standardised(evidence[fold != k], labels[fold != k])
        held_out[fold == k] = _sigmoid(evidence[fold == k] @ weights[:-1] + weights[-1])
    return _standardised(evidence, labels), held_out


def _standardised(evidence: Doubles, labels: NDArray[Any]) -> Doubles:
    """Fitted on columns brought to one scale, so that the penalty treats them alike."""
    middle, spread = evidence.mean(axis=0), evidence.std(axis=0)
    spread = np.where(spread > 0, spread, 1)
    design = np.column_stack([(evidence - middle) / spread, np.ones(len(evidence))])
    weights = _logistic(design, labels, 1.0)
    slopes = weights[:-1] / spread
    return np.append(slopes, weights[-1] - middle @ slopes)


def _logistic(design: Doubles, target: NDArray[Any], penalty: float) -> Doubles:
    """Newton's method. The last column is the constant, which is not penalised."""
    weights = np.zeros(design.shape[1])
    pull = np.full(len(weights), penalty)
    pull[-1] = 0

    def loss(tried: Doubles) -> float:
        lean = design @ tried
        misfit = np.sum(np.logaddexp(0, lean) - target * lean)
        return float(misfit + np.sum(pull * tried**2) / 2)

    for _ in range(50):
        guess = _sigmoid(design @ weights)
        slope = design.T @ (guess - target) + pull * weights
        curve = (design.T * (guess * (1 - guess))) @ design + np.diag(pull + 1e-9)
        step = np.linalg.solve(curve, slope)
        # A full Newton step can overshoot and never come back.
        while loss(weights - step) > loss(weights) and np.abs(step).max() > 1e-9:
            step /= 2
        weights = weights - step
    return weights


def _sigmoid(values: Doubles) -> Doubles:
    return np.asarray(np.exp(-np.logaddexp(0, -values)))
