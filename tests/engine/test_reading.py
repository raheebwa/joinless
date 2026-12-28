# SPDX-License-Identifier: MIT
"""The reader as a command uses it: the right question, and word of how far it is."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from joinless.engine import deep
from joinless.engine.reading import Watched, open_reader
from joinless.engine.types import Row

PAIRS = [(Row(f"a{i}", {}), Row(f"b{i}", {})) for i in range(100)]


class Slow:
    """A reader that takes a minute a pair, on a clock of its own."""

    def __init__(self, seconds: float = 60) -> None:
        self.now = 0.0
        self.seconds = seconds
        self.said: list[str] = []

    def ask(self, pairs: Sequence[tuple[Row, Row]]) -> list[float]:
        self.now += self.seconds * len(pairs)
        return [float(left.id[1:]) for left, _ in pairs]

    def watched(self) -> Watched:
        return Watched(self.ask, self.said.append, lambda: self.now)


def test_it_says_how_many_pairs_are_read_and_how_long_the_rest_will_take() -> None:
    slow = Slow()
    assert slow.watched().margins(PAIRS) == [float(i) for i in range(100)]
    assert slow.said == [
        "100 pairs to read",
        "read 32 of 100 pairs, 1 h 8 min left",
        "read 64 of 100 pairs, 36 min left",
        "read 96 of 100 pairs, 4 min left",
        "read 100 pairs in 1 h 40 min",
    ]


def test_a_quick_reader_is_not_talked_about_all_the_time() -> None:
    quick = Slow(seconds=0.01)
    quick.watched().margins(PAIRS)
    assert quick.said == ["100 pairs to read", "read 100 pairs in under a minute"]


def test_a_reader_is_asked_the_question_it_is_opened_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[deep.Question] = []

    class Fake:
        def __init__(self, path: Path) -> None:
            assert path == Path("reader.safetensors")

        def margins(
            self, pairs: Sequence[tuple[Row, Row]], *, question: deep.Question
        ) -> list[float]:
            asked.append(question)
            return [1.0] * len(pairs)

    monkeypatch.setattr(deep, "Reader", Fake)
    reader = open_reader(Path("reader.safetensors"), "party")
    assert reader.margins(PAIRS[:2]) == [1.0, 1.0]
    assert asked == [deep.PARTY]
    with pytest.raises(
        ValueError, match=r"'colour' is not one .* product, paper, party"
    ):
        open_reader(Path("reader.safetensors"), "colour")
