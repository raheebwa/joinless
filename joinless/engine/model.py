# SPDX-License-Identifier: MIT
"""Run a fitted tree model from a JSON file with numpy alone (RFC-0006).

The trees come from LightGBM, which is needed to fit a model and never to use one. Walking
500 trees node by node is slow in numpy, so each tree is evaluated without walking it, as
in QuickScorer (Lucchese et al., SIGIR 2015): number the leaves left to right, let every
node whose test fails strike out the leaves on its left, and the answer is the leftmost leaf
still standing. Failed nodes that share a feature are one table lookup.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

SCHEMA = "joinless/tree-model@1"
MAX_LEAVES = 64

# Small enough that one column of lookups stays in the processor's fast cache.
_CHUNK = 4096
_ALL = (1 << MAX_LEAVES) - 1

Doubles = NDArray[np.float64]


class UnusableModel(ValueError):
    """The file is not a model this version can run. Never guessed at (ADR-0013)."""


@dataclass(frozen=True, slots=True)
class Tree:
    """One tree as parallel arrays. A child below zero is leaf ``~child``."""

    feature: Sequence[int]
    threshold: Sequence[float]
    nan_left: Sequence[bool]
    left: Sequence[int]
    right: Sequence[int]
    value: Sequence[float]


@dataclass(frozen=True, slots=True)
class Calibration:
    """Maps a model's raw score to a probability by interpolating between known points."""

    score: Sequence[float]
    probability: Sequence[float]

    def __call__(self, scores: Doubles) -> Doubles:
        return np.interp(scores, self.score, self.probability)


class TreeModel:
    """A calibrated ensemble over named evidence columns."""

    def __init__(
        self,
        names: Sequence[str],
        trees: Sequence[Tree],
        calibration: Calibration,
        scale: float = 1.0,
    ) -> None:
        self.names = tuple(names)
        self.calibration = calibration
        self._trees = tuple(trees)
        self._scale = scale
        self._edges = {
            f: np.unique(
                [
                    t.threshold[i]
                    for t in trees
                    for i, g in enumerate(t.feature)
                    if g == f
                ]
            )
            for f in sorted({f for t in trees for f in t.feature})
        }
        self._compiled = [self._compile(tree) for tree in trees]

    def _compile(
        self, tree: Tree
    ) -> tuple[list[tuple[int, NDArray[np.uint64]]], Doubles]:
        """Per feature, which leaves survive for each position among that feature's edges."""
        order: list[int] = []
        struck: dict[int, int] = {}

        def visit(node: int) -> None:
            if node < 0:
                order.append(~node)
                return
            first = len(order)
            visit(tree.left[node])
            struck[node] = (1 << len(order)) - (1 << first)
            visit(tree.right[node])

        visit(0 if tree.feature else ~0)
        tables = []
        for feature in sorted(set(tree.feature)):
            edges = self._edges[feature]
            # One row per gap between edges, then one for a missing value.
            alive = [_ALL] * (len(edges) + 2)
            for node, leaves in struck.items():
                if tree.feature[node] != feature:
                    continue
                failed_from = int(np.searchsorted(edges, tree.threshold[node])) + 1
                for row in range(failed_from, len(edges) + 1):
                    alive[row] &= ~leaves
                if not tree.nan_left[node]:
                    alive[-1] &= ~leaves
            tables.append((feature, np.array(alive, dtype=np.uint64)))
        return tables, np.array([tree.value[leaf] for leaf in order])

    def raw(self, evidence: NDArray[Any]) -> Doubles:
        """The uncalibrated score, equal to what LightGBM itself gives."""
        if evidence.ndim != 2 or evidence.shape[1] != len(self.names):
            raise ValueError(
                f"expected {len(self.names)} columns, got shape {evidence.shape}"
            )
        total = np.zeros(len(evidence))
        for start in range(0, len(evidence), _CHUNK):
            self._add(evidence[start : start + _CHUNK], total[start : start + _CHUNK])
        return total * self._scale

    def _add(self, rows: NDArray[Any], total: Doubles) -> None:
        position = {}
        for feature, edges in self._edges.items():
            column = rows[:, feature].astype(np.float64)
            position[feature] = np.searchsorted(edges, column) + np.isnan(column)
        alive = np.empty(len(rows), dtype=np.uint64)
        looked_up = np.empty_like(alive)
        one = np.uint64(1)
        for tables, values in self._compiled:
            alive.fill(_ALL)
            for feature, table in tables:
                table.take(position[feature], out=looked_up, mode="clip")
                np.bitwise_and(alive, looked_up, out=alive)
            # Ones below the lowest standing bit count the leaves struck out before it.
            total += values[np.bitwise_count(~alive & (alive - one))]

    def probability(self, evidence: NDArray[Any]) -> Doubles:
        return self.calibration(self.raw(evidence))

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "names": list(self.names),
            "scale": self._scale,
            "calibration": asdict(self.calibration),
            "trees": [asdict(tree) for tree in self._trees],
        }

    @classmethod
    def from_json(cls, document: Any) -> Self:
        found = document.get("schema") if isinstance(document, Mapping) else None
        if found != SCHEMA:
            raise UnusableModel(f"expected schema {SCHEMA!r}, found {found!r}")
        try:
            return cls(
                document["names"],
                [Tree(**tree) for tree in document["trees"]],
                Calibration(**document["calibration"]),
                document["scale"],
            )
        except (KeyError, TypeError, IndexError) as error:
            raise UnusableModel(f"the model is damaged: {error!r}") from error

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_json()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))
