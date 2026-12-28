# SPDX-License-Identifier: MIT
"""One-to-one assignment: each record keeps at most one partner (RFC-0006).

The pairs kept are those that together leave the least probability of a match unexplained,
the product of ``1 - p`` over kept pairs. Unlike adding probabilities up, that never prefers
two 60% guesses to one 99% certainty.

Within one list a record may stand on either side of a pair, and which pairs are best kept
is then a matching in a graph, not an assignment of rows to columns. There the pairs kept
have the largest sum of ``log p`` above a floor: on a benchmark of one product list it found
more of the true pairs than the product above did, and between two lists it was no better.

Records compete only through chains of shared candidates, so each connected group is solved
alone: exactly when it is small enough, best pair first when it is not.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from joinless.engine.types import ScoredPair

# In one list, a pair less likely than this is kept only where nothing else wants its records.
FLOOR = math.exp(-5)
# Steps, and length, a search for a better matching may take from one record. Without them
# the answer would be exact, and on real candidates neither comes near being reached.
MOST_STEPS = 1000
_LONGEST = 100

# Steps an exact solution may take in one group: rows squared times columns. About a second.
MOST_WORK = 2_000_000


class Dropped(NamedTuple):
    pair: ScoredPair
    winner: ScoredPair


class Assignment(NamedTuple):
    """Every pair given, once: kept, or dropped with the kept pair that took its record."""

    kept: list[ScoredPair]
    dropped: list[Dropped]


Node = tuple[int, str]  # which list a record is in, and its identifier


def assign(
    pairs: Iterable[ScoredPair], most_work: int = MOST_WORK, *, one_list: bool = False
) -> Assignment:
    """The answer depends on the pairs alone, not on the order they arrive in.

    With ``one_list`` an identifier means the same record on either side.
    """

    def ends(pair: ScoredPair) -> tuple[Node, Node]:
        return (0, pair.left), (0 if one_list else 1, pair.right)

    ordered = sorted(pairs, key=lambda p: (-p.probability, p.left, p.right))
    kept: list[ScoredPair] = []
    dropped: list[Dropped] = []
    for group in _groups(ordered, ends):
        taken: dict[Node, ScoredPair] = {}
        best = _matched(group) if one_list else _best(group, most_work)
        # What the exact answer leaves free is then filled best first, so in a group too
        # large to solve this second step is the whole answer.
        for pair in [*best, *group]:
            left, right = ends(pair)
            if left not in taken and right not in taken:
                taken[left] = taken[right] = pair
                kept.append(pair)
        for pair in group:
            takers = [taken[end] for end in ends(pair) if end in taken]
            if pair not in takers:
                dropped.append(Dropped(pair, max(takers, key=lambda p: p.probability)))
    return Assignment(kept, dropped)


def _groups(
    pairs: Sequence[ScoredPair], ends: Callable[[ScoredPair], tuple[Node, Node]]
) -> list[list[ScoredPair]]:
    """Split into sets of pairs that share no record with one another."""
    parent: dict[Node, Node] = {}

    def root(node: Node) -> Node:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = node = parent[parent[node]]
        return node

    for pair in pairs:
        left, right = map(root, ends(pair))
        parent[left] = right
    groups: dict[Node, list[ScoredPair]] = {}
    for pair in pairs:
        groups.setdefault(root(ends(pair)[0]), []).append(pair)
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


def _matched(group: Sequence[ScoredPair]) -> list[ScoredPair]:
    """The heaviest matching of one list's records, for pairs given best first.

    A matching can be improved exactly when some path or cycle gains by swapping the pairs on
    it that are kept with those that are not. So start from best first, and swap until no
    record begins such a path.
    """
    near: dict[str, dict[str, float]] = {}
    for pair in group:
        worth = math.log(max(pair.probability, FLOOR) / FLOOR)
        if worth > 0:
            near.setdefault(pair.left, {}).setdefault(pair.right, worth)
            near.setdefault(pair.right, {}).setdefault(pair.left, worth)
    partner: dict[str, str] = {}
    for pair in group:
        kept_already = pair.left in partner or pair.right in partner
        if pair.right in near.get(pair.left, ()) and not kept_already:
            partner[pair.left], partner[pair.right] = pair.right, pair.left
    improving = True
    while improving:
        improving = False
        for record in near:
            while path := _better(near, partner, record):
                improving = True
                for one in (record, *(one for pair in path for one in pair)):
                    partner.pop(partner.pop(one, one), None)
                for one, other in path:
                    partner[one], partner[other] = other, one
    return [p for p in group if partner.get(p.left) == p.right]


def _better(
    near: dict[str, dict[str, float]], partner: dict[str, str], start: str
) -> list[tuple[str, str]]:
    """Pairs that, taken from ``start`` on in place of those they clash with, gain weight.

    A path is given up as soon as the pairs taken no longer outweigh those they replace.
    That misses nothing: without such a beginning the rest of a gaining path gains more, and
    it is found from the record it begins at.
    """
    freed = partner.get(start)
    path: list[tuple[str, str]] = []
    seen = {start}
    steps = 0

    def search(record: str, gain: float) -> bool:
        nonlocal steps
        for other, worth in near[record].items():  # heaviest first
            if gain + worth <= 1e-9 or steps == MOST_STEPS or len(path) == _LONGEST:
                return False
            if other in seen or other == partner.get(record):
                continue
            steps += 1
            path.append((record, other))
            next_record = partner.get(other)
            if next_record is None or other == freed:
                return True
            left = gain + worth - near[other][next_record]
            if left > 1e-9:
                return True
            seen.update((other, next_record))
            if search(next_record, left):
                return True
            seen.difference_update((other, next_record))
            path.pop()
        return False

    return (
        path if search(start, -near[start][freed] if freed is not None else 0.0) else []
    )
