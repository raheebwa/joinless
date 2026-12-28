# SPDX-License-Identifier: MIT
"""The deep reader as the commands use it: one question, and word of how far it is.

It reads about one pair a second, so a run that says nothing for an hour looks like one that
has stopped.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from joinless.engine.second import Reader
from joinless.engine.types import Row

_AT_ONCE = (
    32  # enough that threads seldom wait for the last pair, few enough to report on
)
_QUIET = 10.0  # seconds between two reports

Pairs = Sequence[tuple[Row, Row]]


def open_reader(
    path: Path, question: str, say: Callable[[str], None] | None = None
) -> Reader:
    """``question`` is a name in :data:`joinless.engine.deep.QUESTIONS`."""
    from joinless.engine import deep

    if question not in deep.QUESTIONS:
        known = ", ".join(deep.QUESTIONS)
        raise ValueError(
            f"the question {question!r} is not one the reader knows: {known}"
        )
    reader = deep.Reader(path)
    ask = partial(reader.margins, question=deep.QUESTIONS[question])
    return Watched(ask, say or _nothing)


class Watched:
    """Hands the pairs on a few at a time, and says how many are done and what is left."""

    def __init__(
        self,
        ask: Callable[[Pairs], Sequence[float]],
        say: Callable[[str], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ask = ask
        self._say = say
        self._clock = clock

    def margins(self, pairs: Pairs, /) -> list[float]:
        started = said = self._clock()
        self._say(f"{len(pairs)} pairs to read")
        margins: list[float] = []
        while len(margins) < len(pairs):
            margins += self._ask(pairs[len(margins) : len(margins) + _AT_ONCE])
            now = self._clock()
            if now - said >= _QUIET and len(margins) < len(pairs):
                left = (now - started) / len(margins) * (len(pairs) - len(margins))
                self._say(
                    f"read {len(margins)} of {len(pairs)} pairs, {_lasting(left)} left"
                )
                said = now
        self._say(f"read {len(pairs)} pairs in {_lasting(self._clock() - started)}")
        return margins


def _lasting(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "under a minute"
    return (
        f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"
    )


def _nothing(_: str) -> None:
    """For a server, whose log holds one line for each request."""
