# SPDX-License-Identifier: MIT
"""Calibration: isotonic regression whose every step rests on enough pairs.

Plain isotonic regression (pool adjacent violators) fits a step function through the
validation scores. Where the classifier nearly separates the validation pairs, it makes
steps out of two or three pairs: a step at exactly 0.5 because one of two pairs matched.
Such a step is noise, and the three-answer thresholds then have nothing to stand on, so
``t_lo``, ``t_forced`` and ``t_hi`` can all land on it.

:class:`Calibrator` runs pool adjacent violators and then pools any step holding fewer
than ``min_points`` pairs into the neighbouring step whose probability is closer (the
larger one on a tie). Pooling two adjacent steps of a non-decreasing sequence keeps it
non-decreasing, so the result is still monotone. Between steps the map is interpolated
linearly, and scores outside the fitted range are clipped to the end steps, as
scikit-learn's ``IsotonicRegression(out_of_bounds="clip")`` does.
"""

from __future__ import annotations

from typing import Any

import numpy as np

Array = np.ndarray[Any, Any]


class Calibrator:
    """A monotone map from classifier scores to probabilities."""

    def __init__(self, min_points: int = 10) -> None:
        if min_points < 1:
            raise ValueError("min_points must be at least 1")
        self.min_points = min_points
        self.knots: tuple[Array, Array] | None = None

    def fit(self, scores: Array, labels: Array) -> Calibrator:
        x = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        values, inverse = np.unique(x, return_inverse=True)
        # One block per distinct score: [sum of labels, count, lowest, highest score].
        blocks = [
            [float(s), float(c), float(v), float(v)]
            for s, c, v in zip(
                np.bincount(inverse, weights=y),
                np.bincount(inverse),
                values,
                strict=True,
            )
        ]
        stack: list[list[float]] = []
        for block in blocks:
            stack.append(block)
            while len(stack) > 1 and (
                stack[-2][0] / stack[-2][1] >= stack[-1][0] / stack[-1][1]
            ):
                top = stack.pop()
                stack[-1] = _pooled(stack[-1], top)
        while len(stack) > 1:
            k = min(range(len(stack)), key=lambda i: stack[i][1])
            if stack[k][1] >= self.min_points:
                break
            mean = stack[k][0] / stack[k][1]
            gaps = [
                (abs(stack[n][0] / stack[n][1] - mean), -n)
                for n in (k - 1, k + 1)
                if 0 <= n < len(stack)
            ]
            n = -min(gaps)[1]
            low, high = min(k, n), max(k, n)
            stack[low : high + 1] = [_pooled(stack[low], stack[high])]
        xs = [v for b in stack for v in (b[2], b[3])]
        ys = [b[0] / b[1] for b in stack for _ in (0, 1)]
        self.knots = np.array(xs), np.array(ys)
        return self

    def predict(self, scores: Array) -> Array:
        if self.knots is None:
            raise RuntimeError("the calibrator must be fitted first: call fit()")
        xs, ys = self.knots
        return np.interp(np.asarray(scores, dtype=np.float64), xs, ys)


def _pooled(a: list[float], b: list[float]) -> list[float]:
    return [a[0] + b[0], a[1] + b[1], min(a[2], b[2]), max(a[3], b[3])]
