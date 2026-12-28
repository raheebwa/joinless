# SPDX-License-Identifier: MIT
"""One-to-one assignment: the best set of links in which no record is used twice."""

from __future__ import annotations

import math
import random
from itertools import permutations

from hypothesis import given
from hypothesis import strategies as st

from joinless.engine.assign import assign
from joinless.engine.types import ScoredPair


def pairs(*found: tuple[str, str, float]) -> list[ScoredPair]:
    return [ScoredPair(*f) for f in found]


def kept(scored: list[ScoredPair], **options: int) -> set[tuple[str, str]]:
    return {(p.left, p.right) for p in assign(scored, **options).kept}


def strength(chosen: list[ScoredPair]) -> float:
    return sum(-math.log(1 - p.probability) for p in chosen)


def test_the_assignment_looks_past_the_best_single_pair() -> None:
    scored = pairs(("a", "x", 0.9), ("a", "y", 0.89), ("b", "x", 0.88))
    assert kept(scored) == {("a", "y"), ("b", "x")}


def test_two_weak_links_do_not_outvote_a_certain_one() -> None:
    scored = pairs(("a", "x", 0.99), ("a", "y", 0.6), ("b", "x", 0.6))
    assert kept(scored) == {("a", "x")}


def test_a_group_too_large_to_solve_is_taken_best_first() -> None:
    scored = pairs(("a", "x", 0.9), ("a", "y", 0.89), ("b", "x", 0.88))
    assert kept(scored, most_work=1) == {("a", "x")}


def test_a_dropped_pair_names_the_stronger_pair_that_took_its_record() -> None:
    scored = pairs(("a", "x", 0.95), ("b", "y", 0.9), ("a", "y", 0.4))
    (dropped,) = assign(scored).dropped
    assert (dropped.pair, dropped.winner) == (scored[2], scored[0])


def test_a_record_may_have_the_same_identifier_in_both_lists() -> None:
    assert kept(pairs(("1", "2", 0.9), ("2", "1", 0.9))) == {("1", "2"), ("2", "1")}


def test_impossible_pairs_are_still_accounted_for() -> None:
    result = assign(
        pairs(("a", "x", 0.0), ("a", "y", 0.0), ("b", "x", 0.0), ("b", "y", 1.0))
    )
    assert ("b", "y") in {(p.left, p.right) for p in result.kept}
    assert len(result.kept) + len(result.dropped) == 4


def test_nothing_gives_nothing() -> None:
    assert assign([]) == ([], [])


_scored = st.dictionaries(
    st.tuples(st.sampled_from("abcd"), st.sampled_from("wxyz")),
    st.sampled_from([0.0, 0.2, 0.5, 0.8, 0.9, 0.99]),
    max_size=10,
).map(lambda found: [ScoredPair(a, b, p) for (a, b), p in found.items()])


@given(_scored)
def test_no_other_choice_of_links_is_stronger(scored: list[ScoredPair]) -> None:
    result = assign(scored)
    lefts, rights = [p.left for p in result.kept], [p.right for p in result.kept]
    assert len(set(lefts)) == len(lefts)
    assert len(set(rights)) == len(rights)
    weight = {(p.left, p.right): strength([p]) for p in scored}
    best = max(
        sum(weight.get(pair, 0.0) for pair in zip("abcd", order, strict=True))
        for order in permutations("wxyz")
    )
    assert math.isclose(strength(result.kept), best, abs_tol=1e-9)


@given(_scored, st.randoms(use_true_random=False), st.sampled_from([0, 10_000]))
def test_every_pair_is_answered_once_whatever_the_order(
    scored: list[ScoredPair], rng: random.Random, most_work: int
) -> None:
    result = assign(scored, most_work)
    assert sorted(
        map(repr, [*result.kept, *(d.pair for d in result.dropped)])
    ) == sorted(map(repr, scored))
    for pair, winner in result.dropped:
        assert winner in result.kept
        assert winner.left == pair.left or winner.right == pair.right
    shuffled = rng.sample(scored, len(scored))
    assert assign(shuffled, most_work) == result
