# SPDX-License-Identifier: MIT
"""The second look: which pairs are read again, and what the reading then counts for."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from joinless.engine.decide import Policy
from joinless.engine.second import EVIDENCE, READER, SecondLook, evidence, learn

POLICY = Policy(0.5, 0.5)
# Only the first look and the margin count, and equally.
PLAIN = SecondLook((1, 1, 0, 0, 0, 0, 0, 0, 0), POLICY, (0.01, 0.99), 2)


def places(*pairs: tuple[int, int]) -> Any:
    """Records of two lists, which share no number."""
    return np.array(pairs, dtype=np.int64) + [0, 100]


def column(name: str, found: Any) -> list[float]:
    values: list[float] = found[:, EVIDENCE.index(name)].tolist()
    return values


def known(count: int) -> Any:
    return np.zeros((count, 2), dtype=bool)


def test_only_doubtful_pairs_are_read_and_only_the_likeliest_of_a_record() -> None:
    chances = np.array([0.5, 0.9, 0.2, 0.995, 0.005, 0.3])
    wanted = PLAIN.wants(
        places((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)), chances, one_list=False
    )
    assert wanted.tolist() == [True, True, False, False, False, True]


def test_which_of_equally_likely_pairs_is_read_does_not_depend_on_their_order() -> None:
    pairs, chances = places((0, 2), (0, 0), (0, 1)), np.full(3, 0.5)
    assert PLAIN.wants(pairs, chances, one_list=False).tolist() == [False, True, True]


def test_in_one_list_a_pair_is_read_if_it_is_likely_for_either_of_its_records() -> None:
    pairs = np.array([(0, 1), (0, 2), (0, 3), (3, 4)])
    chances = np.array([0.9, 0.8, 0.7, 0.6])
    once = replace(PLAIN, reads=1)
    assert once.wants(pairs, chances, one_list=False).tolist() == [1, 0, 0, 1]
    assert once.wants(pairs, chances, one_list=True).tolist() == [1, 1, 1, 1]
    chances[3] = 0.8
    assert once.wants(pairs, chances, one_list=True).tolist() == [1, 1, 0, 1]


def test_in_one_list_a_rival_may_stand_on_either_side() -> None:
    chances = 1 / (1 + np.exp(-np.array([2.0, 1.0])))
    pairs = np.array([(0, 1), (1, 2)])
    found = evidence(pairs, chances, np.full(2, np.nan), known(2))
    assert column("smaller lead", found) == pytest.approx([1, -1])


def test_an_unread_pair_leans_the_way_the_first_look_did() -> None:
    found = evidence(
        places((0, 0), (1, 1), (2, 2)),
        np.array([0.9, 0.1, 0.5]),
        np.array([np.nan, np.nan, 2.5]),
        known(3),
    )
    assert column(READER, found) == [3, -5, 2.5]
    assert column("not read", found) == [1, 1, 0]


def test_a_pair_is_weighed_against_the_best_rival_of_each_record() -> None:
    # Unread, so the provisional score is the first look's log-odds, less one when negative.
    chances = 1 / (1 + np.exp(-np.array([2.0, 1.5, 3.0])))
    found = evidence(
        places((0, 0), (0, 1), (1, 1)), chances, np.full(3, np.nan), known(3)
    )
    left = column("lead over the left record's best rival", found)
    right = column("lead over the right record's best rival", found)
    assert left == pytest.approx([0.5, -0.5, 8])  # 8: as far ahead as is counted
    assert right == pytest.approx([8, -1.5, 1.5])
    assert column("smaller lead", found) == pytest.approx([0.5, -1.5, 1.5])


def test_what_was_read_moves_the_rivals_too() -> None:
    pairs, chances = places((0, 0), (0, 1)), np.array([0.5, 0.5])
    found = evidence(pairs, chances, np.array([2.0, -1.0]), known(2))
    lead = column("lead over the left record's best rival", found)
    assert lead == pytest.approx([1.2 * 3, -1.2 * 3])


def test_a_certain_first_look_is_not_infinitely_certain() -> None:
    found = evidence(places((0, 0)), np.array([1.0]), np.array([np.nan]), known(1))
    assert np.isfinite(found).all()


def test_a_pair_too_unlikely_to_look_at_keeps_its_first_probability() -> None:
    pairs, chances = places((0, 0), (1, 1)), np.array([0.005, 0.5])
    margins = np.array([np.nan, 2.0])
    second = PLAIN.probability(pairs, chances, margins, known(2))
    assert second.tolist() == pytest.approx([0.005, 1 / (1 + np.exp(-2))])


@pytest.mark.parametrize(
    "broken",
    [
        {"weights": (1.0,)},
        {"weights": (float("nan"),) * 9},
        {"band": (0.9, 0.1)},
        {"reads": 0},
    ],
)
def test_a_second_look_that_cannot_work_is_refused(broken: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="second look"):
        replace(PLAIN, **broken)


def _doubtful(size: int) -> tuple[Any, Any, Any, Any]:
    """Pairs of which the first look knows nothing and the reader nearly everything."""
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, size)
    margins = 4.0 * truth - 2 + rng.normal(0, 1, size)
    chances = rng.uniform(0.4, 0.6, size)
    chances[:20], truth[:20] = 0.001, 0
    alone = np.arange(size, dtype=np.int64)
    return np.column_stack([alone, alone + size]), chances, margins, truth


def test_it_learns_to_trust_a_good_reader() -> None:
    pairs, chances, margins, truth = _doubtful(400)
    asked: list[int] = []

    def read(wanted: Any) -> Sequence[float]:
        asked.extend(wanted.tolist())
        return margins[wanted].tolist()  # type: ignore[no-any-return]

    seen: list[Any] = []

    def choose(held_out: Any, labels: Any) -> Policy:
        seen.append((held_out, labels))
        return Policy.for_f1(held_out, labels)

    views = [(chances, known(400)), (chances, known(400))]
    look = learn(
        pairs,
        views,
        truth,
        range(400),
        read,
        choose,
        band=(0.01, 0.99),
        reads=1,
        one_list=False,
    )
    assert asked == [*range(20, 400)]  # once each, though two views asked for them
    margins[:20] = np.nan
    second = look.probability(pairs, chances, margins, known(400))
    assert np.mean((second > look.policy.match_at) == truth) > 0.95
    # The policy was chosen on every pair in both views, by weights that had not seen it.
    ((held_out, labels),) = seen
    assert labels.tolist() == truth.tolist() * 2
    assert held_out[:20].tolist() == [0.001] * 20
    assert held_out[20:400].tolist() != second[20:].tolist()
