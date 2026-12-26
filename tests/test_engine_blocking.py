# SPDX-License-Identifier: MIT
"""Candidate generation: which pairs are ever looked at, without a cross product."""

from __future__ import annotations

import pytest

from joinless.engine.blocking import blocking_recall, candidate_pairs


def _as_set(li: object, ri: object) -> set[tuple[int, int]]:
    return set(zip(li.tolist(), ri.tolist(), strict=True))  # type: ignore[attr-defined]


LEFT = [
    "varokin camera ab 123 silver",
    "quilmet router cd 456",
    "ostrelo drive ef 789 rugged",
    "zundrel keyboard quiet",
]
RIGHT = [
    "quilmet wireless router cd456",
    "silver varokin camera ab123",
    "zundrel quiet keyboard",
    "ostrelo rugged drive",
    "unrelated monitor slim",
]


def test_each_record_finds_its_counterpart_among_its_nearest_neighbours() -> None:
    li, ri = candidate_pairs(LEFT, RIGHT, top_k=1)
    assert {(0, 1), (1, 0), (2, 3), (3, 2)} <= _as_set(li, ri)


def test_neighbours_are_taken_in_both_directions() -> None:
    # The left record's single nearest neighbour is right 0, yet right 1's own
    # nearest left record is that same left record, so the pair is proposed too.
    li, ri = candidate_pairs(["red apple"], ["red apple", "apple pie"], top_k=1)
    assert _as_set(li, ri) == {(0, 0), (0, 1)}


def test_each_candidate_pair_is_proposed_once() -> None:
    li, ri = candidate_pairs(LEFT, RIGHT, top_k=3)
    assert len(_as_set(li, ri)) == len(li)


def test_splitting_the_work_into_small_chunks_finds_the_same_candidates() -> None:
    whole = _as_set(*candidate_pairs(LEFT, RIGHT, top_k=2))
    chunked = _as_set(*candidate_pairs(LEFT, RIGHT, top_k=2, work_budget=1))
    assert chunked == whole


def test_records_sharing_a_model_number_are_paired_even_with_no_words_in_common() -> (
    None
):
    left = ["alpha", "beta"]
    right = ["gamma", "delta"]
    li, ri = candidate_pairs(
        left,
        right,
        top_k=1,
        left_codes=[frozenset({"xq900"}), frozenset()],
        right_codes=[frozenset(), frozenset({"xq900"})],
    )
    assert (0, 1) in _as_set(li, ri)


def test_a_model_number_shared_by_too_many_records_does_not_pair_them() -> None:
    left = ["alpha", "beta", "kappa"]
    right = ["gamma", "delta"]
    common = frozenset({"x100"})
    li, ri = candidate_pairs(
        left,
        right,
        top_k=1,
        left_codes=[common, common, common],
        right_codes=[common, frozenset()],
        max_code_frequency=2,
    )
    assert _as_set(li, ri) == set()


def test_a_word_present_in_too_many_records_is_not_used_to_propose_pairs() -> None:
    left = ["shared a", "shared b", "shared c"]
    right = ["shared x", "shared y"]
    li, _ = candidate_pairs(left, right, top_k=5, max_term_frequency=2)
    assert len(li) == 0


def test_records_without_any_words_have_no_text_candidates() -> None:
    li, _ = candidate_pairs(["", "  "], ["", "--"], top_k=3)
    assert len(li) == 0


def test_empty_tables_have_no_candidates() -> None:
    li, ri = candidate_pairs([], ["a"], top_k=3)
    assert len(li) == len(ri) == 0


def test_blocking_recall_is_the_share_of_true_matches_among_the_candidates() -> None:
    candidates = [("a", "1"), ("b", "2"), ("c", "9")]
    assert blocking_recall(candidates, [("a", "1"), ("c", "3")]) == 0.5


def test_blocking_recall_without_any_true_match_is_refused() -> None:
    with pytest.raises(ValueError, match="true match"):
        blocking_recall([("a", "1")], [])


def test_records_whose_names_agree_are_proposed_though_their_text_says_otherwise() -> (
    None
):
    shared_a = "ships worldwide from our warehouse with tracked delivery included"
    shared_b = "refurbished stock tested by engineers with a full year of cover"
    left_full = [f"varokin camera {shared_a}", f"quilmet router {shared_b}"]
    right_full = [f"varokin camera {shared_b}", f"quilmet router {shared_a}"]
    names = (["varokin camera", "quilmet router"], ["varokin camera", "quilmet router"])
    plain = _as_set(*candidate_pairs(left_full, right_full, top_k=1))
    assert (0, 0) not in plain
    both = _as_set(
        *candidate_pairs(left_full, right_full, top_k=1, extra_views=[names])
    )
    assert {(0, 0), (1, 1)} <= both
