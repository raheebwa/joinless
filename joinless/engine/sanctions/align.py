# SPDX-License-Identifier: MIT
"""Pairs up the words of two names."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from joinless.engine.sanctions.names import Token, joined, likeness

ALIKE = 0.75


class Aligned(NamedTuple):
    pairs: list[tuple[Token, Token, float]]
    only_asked: list[Token]
    only_listed: list[Token]


def align(asked: Sequence[Token], listed: Sequence[Token]) -> Aligned:
    """Pairs up words whatever their order, best pairs first, then respaced ones."""
    options = sorted(
        (
            (likeness(left, right), i, j)
            for i, left in enumerate(asked)
            for j, right in enumerate(listed)
        ),
        key=lambda option: (-option[0], option[1], option[2]),
    )
    pairs = []
    left_over, right_over = dict(enumerate(asked)), dict(enumerate(listed))
    for alike, i, j in options:
        if alike < ALIKE:
            break
        if i in left_over and j in right_over:
            pairs.append((left_over.pop(i), right_over.pop(j), alike))
    pairs += _respaced(left_over, right_over)
    pairs += [(a, b, alike) for b, a, alike in _respaced(right_over, left_over)]
    return Aligned(pairs, list(left_over.values()), list(right_over.values()))


def _respaced(
    whole: dict[int, Token], parts: dict[int, Token]
) -> list[tuple[Token, Token, float]]:
    found = []
    for i, word in list(whole.items()):
        for j in list(parts):
            if j + 1 in parts:
                together = joined(parts[j], parts[j + 1])
                if (alike := likeness(word, together)) >= 0.9:
                    del whole[i], parts[j], parts[j + 1]
                    found.append((word, together, alike))
                    break
    return found
