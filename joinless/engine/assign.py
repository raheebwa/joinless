# SPDX-License-Identifier: MIT
"""One-to-one assignment: each record keeps at most one partner (RFC-0006).

The pairs kept are those that together leave the least probability of a match unexplained,
the product of ``1 - p`` over kept pairs. Unlike adding probabilities up, that never prefers
two 60% guesses to one 99% certainty.

Records compete only through chains of shared candidates, so each connected group is solved
alone: exactly when it is small enough, best pair first when it is not.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from joinless.engine.types import ScoredPair

# Steps an exact solution may take in one group: rows squared times columns. About a second.
MOST_WORK = 2_000_000


class Dropped(NamedTuple):
    pair: ScoredPair
    winner: ScoredPair


class Assignment(NamedTuple):
    """Every pair given, once: kept, or dropped with the kept pair that took its record."""

    kept: list[ScoredPair]
    dropped: list[Dropped]


def assign(pairs: Iterable[ScoredPair], most_work: int = MOST_WORK) -> Assignment:
    """The answer depends on the pairs alone, not on the order they arrive in."""
    ordered = sorted(pairs, key=lambda p: (-p.probability, p.left, p.right))
    kept: list[ScoredPair] = []
    dropped: list[Dropped] = []
    for group in _groups(ordered):
        left: dict[str, ScoredPair] = {}
        right: dict[str, ScoredPair] = {}
        # What the exact answer leaves free is then filled best first, so in a group too
        # large to solve this second step is the whole answer.
        for pair in [*_best(group, most_work), *group]:
            if pair.left not in left and pair.right not in right:
                left[pair.left] = right[pair.right] = pair
        kept += left.values()
        for pair in group:
            takers = [
                side[key]
                for side, key in ((left, pair.left), (right, pair.right))
                if key in side
            ]
            if pair not in takers:
                dropped.append(Dropped(pair, max(takers, key=lambda p: p.probability)))
    return Assignment(kept, dropped)


def _groups(pairs: Sequence[ScoredPair]) -> list[list[ScoredPair]]:
    """Split into sets of pairs that share no record with one another."""
    parent: dict[tuple[int, str], tuple[int, str]] = {}

    def root(node: tuple[int, str]) -> tuple[int, str]:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = node = parent[parent[node]]
        return node

    for pair in pairs:
        parent[root((0, pair.left))] = root((1, pair.right))
    groups: dict[tuple[int, str], list[ScoredPair]] = {}
    for pair in pairs:
        groups.setdefault(root((0, pair.left)), []).append(pair)
    return list(groups.values())


def _best(group: Sequence[ScoredPair], most_work: int) -> list[ScoredPair]:
    lefts = {key: i for i, key in enumerate(dict.fromkeys(p.left for p in group))}
    rights = {key: i for i, key in enumerate(dict.fromkeys(p.right for p in group))}
    small, large = sorted((len(lefts), len(rights)))
    if small == 1 or small * small * large > most_work:
        return []
    flip = len(lefts) > len(rights)
    weight = [[0.0] * large for _ in range(small)]
    at: dict[tuple[int, int], ScoredPair] = {}
    for pair in reversed(group):  # so that of a repeated pair the stronger one stays
        row, column = lefts[pair.left], rights[pair.right]
        cell = (column, row) if flip else (row, column)
        weight[cell[0]][cell[1]] = -math.log(max(1 - pair.probability, 1e-9))
        at[cell] = pair
    return [at[cell] for cell in enumerate(_heaviest(weight)) if cell in at]


def _heaviest(weight: Sequence[Sequence[float]]) -> list[int]:
    """The column given to each row by the Hungarian method, for no more rows than columns."""
    rows, columns = len(weight), len(weight[0])
    row_price, column_price = [0.0] * (rows + 1), [0.0] * (columns + 1)
    owner = [0] * (columns + 1)  # rows count from 1, so that 0 means nobody
    for row in range(1, rows + 1):
        owner[0] = row
        column = 0
        slack = [math.inf] * (columns + 1)
        came_from = [0] * (columns + 1)
        reached = [False] * (columns + 1)
        while owner[column]:
            reached[column] = True
            current, step, following = owner[column], math.inf, 0
            for j in range(1, columns + 1):
                if reached[j]:
                    continue
                reduced = (
                    -weight[current - 1][j - 1] - row_price[current] - column_price[j]
                )
                if reduced < slack[j]:
                    slack[j], came_from[j] = reduced, column
                if slack[j] < step:
                    step, following = slack[j], j
            for j in range(columns + 1):
                if reached[j]:
                    row_price[owner[j]] += step
                    column_price[j] -= step
                else:
                    slack[j] -= step
            column = following
        while column:
            owner[column] = owner[came_from[column]]
            column = came_from[column]
    given = [0] * rows
    for column in range(1, columns + 1):
        if owner[column]:
            given[owner[column] - 1] = column - 1
    return given
