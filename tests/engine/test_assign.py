# SPDX-License-Identifier: MIT
"""One-to-one assignment: the best set of links in which no record is used twice."""

from __future__ import annotations

import math
import random
from itertools import permutations

from hypothesis import given, settings
from hypothesis import strategies as st
from pytest import MonkeyPatch

from joinless.engine import assign as module
from joinless.engine.assign import MOST_WORK, assign
from joinless.engine.types import ScoredPair


def pairs(*found: tuple[str, str, float]) -> list[ScoredPair]:
    return [ScoredPair(*f) for f in found]


def kept(scored: list[ScoredPair], most_work: int = MOST_WORK) -> set[tuple[str, str]]:
    return {(p.left, p.right) for p in assign(scored, most_work).kept}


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


# --- one list, where a record may stand on either side ---------------------------------


def worth(pair: ScoredPair) -> float:
    return max(0.0, math.log(max(pair.probability, 1e-9)) + 5)


def heaviest(scored: list[ScoredPair]) -> float:
    """By trying everything: leave the first pair out, or take it and what it still allows."""
    if not scored:
        return 0.0
    first, *rest = scored
    used = {first.left, first.right}
    allowed = [p for p in rest if not used & {p.left, p.right}]
    return max(heaviest(rest), worth(first) + heaviest(allowed))


def test_in_one_list_a_record_is_the_same_record_on_either_side() -> None:
    scored = pairs(("a", "b", 0.9), ("b", "c", 0.8), ("d", "a", 0.7))
    result = assign(scored, one_list=True)
    # Two likely links, though the likeliest pair of all then has to go.
    assert {(p.left, p.right) for p in result.kept} == {("b", "c"), ("d", "a")}
    assert [(d.pair, d.winner) for d in result.dropped] == [(scored[0], scored[1])]
    assert len(assign(scored[:2]).kept) == 2


def test_a_ring_of_three_records_keeps_its_best_pair() -> None:
    scored = pairs(("a", "b", 0.9), ("b", "c", 0.8), ("c", "a", 0.95))
    assert assign(scored, one_list=True).kept == [scored[2]]


def test_a_very_unlikely_pair_never_costs_a_likelier_one() -> None:
    scored = pairs(("a", "b", 0.5), ("a", "c", 0.006), ("b", "d", 0.006), ("e", "f", 0))
    assert set(assign(scored, one_list=True).kept) == {scored[0], scored[3]}


_graph = st.dictionaries(
    st.sampled_from([(a, b) for a in "abcdefgh" for b in "abcdefgh" if a < b]),
    st.sampled_from([0.0, 0.006, 0.02, 0.1, 0.3, 0.5, 0.8, 0.9, 0.99, 1.0]),
    max_size=16,
).map(lambda found: [ScoredPair(a, b, p) for (a, b), p in found.items()])


@settings(max_examples=400)
@given(_graph, st.randoms(use_true_random=False))
def test_no_other_choice_within_one_list_weighs_more(
    scored: list[ScoredPair], rng: random.Random
) -> None:
    result = assign(scored, one_list=True)
    used = [record for p in result.kept for record in (p.left, p.right)]
    assert len(set(used)) == len(used)
    assert math.isclose(sum(map(worth, result.kept)), heaviest(scored), abs_tol=1e-6)
    assert len(result.kept) + len(result.dropped) == len(scored)
    for pair, winner in result.dropped:
        assert winner in result.kept
        assert {winner.left, winner.right} & {pair.left, pair.right}
    assert assign(rng.sample(scored, len(scored)), one_list=True) == result


def test_out_of_steps_the_answer_is_still_a_matching(monkeypatch: MonkeyPatch) -> None:
    rng = random.Random(0)
    scored = [
        ScoredPair(f"{a}", f"{b}", rng.uniform(0.1, 1))
        for a in range(30)
        for b in range(a)
    ]
    found = sum(map(worth, assign(scored, one_list=True).kept))
    monkeypatch.setattr(module, "MOST_STEPS", 1)
    hurried = assign(scored, one_list=True).kept
    assert len({r for p in hurried for r in (p.left, p.right)}) == 2 * len(hurried)
    assert sum(map(worth, hurried)) <= found
