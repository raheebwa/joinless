# SPDX-License-Identifier: MIT
"""The matcher end to end: fit on labelled pairs, score, link, save and load."""

from __future__ import annotations

import copy
import math
import random
from collections import Counter
from pathlib import Path

import pytest
from _engine_catalogue import Catalogue, Variants, build_catalogue, build_variants

from joinless.engine import Decision, FieldSpec, Matcher, Schema, ScoredPair
from joinless.engine.blocking import blocking_recall


@pytest.fixture(scope="module")
def catalogue() -> Catalogue:
    return build_catalogue(n_families=60)


@pytest.fixture(scope="module")
def fitted(catalogue: Catalogue) -> Matcher:
    schema = Schema.infer(catalogue.left, catalogue.right)
    matcher = Matcher(schema, target_precision=0.95)
    matcher.fit(catalogue.left, catalogue.right, catalogue.train, catalogue.valid)
    return matcher


def _f1(scored: list[ScoredPair], pairs: list[tuple[str, str, int]]) -> float:
    truth = {(lid, rid) for lid, rid, label in pairs if label}
    predicted = {(s.left_id, s.right_id) for s in scored if s.forced_label}
    tp = len(truth & predicted)
    return 2 * tp / (len(truth) + len(predicted))


def test_a_fitted_matcher_separates_held_out_products_from_their_siblings(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    scored = fitted.score_pairs(catalogue.left, catalogue.right, catalogue.test)
    assert _f1(scored, catalogue.test) >= 0.9


def test_every_scored_pair_carries_a_calibrated_probability_and_a_reason(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    scored = fitted.score_pairs(catalogue.left, catalogue.right, catalogue.test)
    assert [(s.left_id, s.right_id) for s in scored] == [
        (lid, rid) for lid, rid, _ in catalogue.test
    ]
    for s in scored:
        assert 0.0 <= s.probability <= 1.0
        assert s.decision in set(Decision)
        assert s.reason
        assert s.forced_label == (s.probability >= fitted.thresholds.forced)


def test_answered_matches_on_validation_reach_the_target_precision(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    scored = fitted.score_pairs(catalogue.left, catalogue.right, catalogue.valid)
    labels: dict[tuple[object, object], int] = {
        (lid, rid): label for lid, rid, label in catalogue.valid
    }
    answered = [
        labels[s.left_id, s.right_id] for s in scored if s.decision is Decision.MATCH
    ]
    assert answered
    assert sum(answered) / len(answered) >= 0.95


def test_a_conflicting_model_number_lowers_the_probability_of_a_match(
    fitted: Matcher,
) -> None:
    left = [{"id": "a", "title": "Varokin AB-123 compact camera 500GB", "price": 99}]
    right = [
        {"id": "same", "title": "VAROKIN Camera AB 123 500 GB", "price": "$99"},
        {"id": "other", "title": "VAROKIN Camera AB 124 500 GB", "price": "$99"},
    ]
    same, other = fitted.score_pairs(left, right, [("a", "same"), ("a", "other")])
    assert same.probability > other.probability


def test_records_with_missing_and_absent_fields_are_scored_not_refused(
    fitted: Matcher,
) -> None:
    left = [{"id": 1, "title": "Varokin AB-123 camera"}]
    right = [{"id": 2, "title": None, "price": "unknown", "sku": float("nan")}]
    (scored,) = fitted.score_pairs(left, right, [(1, 2)])
    assert math.isfinite(scored.probability)
    assert scored.left_id == 1


def test_linking_finds_most_true_matches_and_never_links_a_record_twice(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    links = fitted.link(catalogue.left, catalogue.right, one_to_one=True)
    matched = [s for s in links if s.decision is Decision.MATCH]
    left_counts = Counter(s.left_id for s in matched)
    right_counts = Counter(s.right_id for s in matched)
    assert max(left_counts.values()) == 1
    assert max(right_counts.values()) == 1
    found = {(s.left_id, s.right_id) for s in matched} & set(catalogue.matches)
    assert len(found) >= 0.8 * len(catalogue.matches)


def test_pairs_dropped_by_the_one_to_one_rule_become_non_matches_with_a_reason(
    fitted: Matcher,
) -> None:
    left = [{"id": "a", "title": "Varokin AB-123 compact camera 500GB"}]
    right = [
        {"id": "r1", "title": "VAROKIN Camera AB 123 500 GB"},
        {"id": "r2", "title": "Varokin AB-123 compact camera 500GB"},
    ]
    links = fitted.link(left, right, one_to_one=True)
    dropped = [s for s in links if s.reason.startswith("one-to-one")]
    kept = [s for s in links if s.decision is not Decision.NON_MATCH]
    assert len(kept) == 1
    assert len(dropped) == 1
    assert dropped[0].decision is Decision.NON_MATCH
    assert kept[0].probability >= dropped[0].probability


def test_without_the_one_to_one_rule_a_record_may_link_to_several(
    fitted: Matcher,
) -> None:
    left = [{"id": "a", "title": "Varokin AB-123 compact camera 500GB"}]
    right = [
        {"id": "r1", "title": "Varokin AB-123 compact camera 500GB"},
        {"id": "r2", "title": "Varokin AB-123 compact camera 500GB"},
    ]
    links = fitted.link(left, right, one_to_one=False)
    kept = [s for s in links if s.decision is not Decision.NON_MATCH]
    assert {s.right_id for s in kept} == {"r1", "r2"}


def test_large_conflict_groups_are_resolved_greedily_with_the_same_guarantee(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    exact = fitted.link(catalogue.left, catalogue.right, one_to_one=True)
    small = copy.copy(fitted)
    small.max_assignment_size = 1
    greedy = small.link(catalogue.left, catalogue.right, one_to_one=True)
    for links in (exact, greedy):
        matched = [s for s in links if s.decision is not Decision.NON_MATCH]
        assert len({s.left_id for s in matched}) == len(matched)
        assert len({s.right_id for s in matched}) == len(matched)


def test_the_candidates_cover_the_true_matches(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    candidates = fitted.candidates(catalogue.left, catalogue.right)
    assert blocking_recall(candidates, catalogue.matches) >= 0.95


def test_a_saved_matcher_loads_back_and_scores_identically(
    tmp_path: Path, catalogue: Catalogue, fitted: Matcher
) -> None:
    path = tmp_path / "model.joinless"
    fitted.save(path)
    loaded = Matcher.load(path)
    before = fitted.score_pairs(catalogue.left, catalogue.right, catalogue.test)
    after = loaded.score_pairs(catalogue.left, catalogue.right, catalogue.test)
    assert before == after


def test_a_file_that_is_not_a_saved_matcher_is_refused(tmp_path: Path) -> None:
    import pickle

    path = tmp_path / "other.pkl"
    path.write_bytes(pickle.dumps({"something": "else"}))
    with pytest.raises(ValueError, match="not a saved"):
        Matcher.load(path)


def test_an_unfitted_matcher_refuses_to_score() -> None:
    matcher = Matcher(Schema([FieldSpec("title")]))
    with pytest.raises(RuntimeError, match="fit"):
        matcher.score_pairs([{"id": 1}], [{"id": 2}], [(1, 2)])
    with pytest.raises(RuntimeError, match="fit"):
        matcher.save("unused")


def test_fitting_needs_both_labels_in_training_and_validation(
    catalogue: Catalogue,
) -> None:
    matcher = Matcher(Schema.infer(catalogue.left, catalogue.right))
    positives = [p for p in catalogue.train if p[2]]
    with pytest.raises(ValueError, match="both"):
        matcher.fit(catalogue.left, catalogue.right, positives, catalogue.valid)
    with pytest.raises(ValueError, match="both"):
        matcher.fit(catalogue.left, catalogue.right, catalogue.train, positives)


def test_a_pair_naming_an_unknown_record_is_refused(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    with pytest.raises(ValueError, match="unknown"):
        fitted.score_pairs(catalogue.left, catalogue.right, [("L0", "nope")])


def test_records_must_carry_unique_ids(fitted: Matcher) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        fitted.score_pairs([{"id": 1}, {"id": 1}], [{"id": 2}], [(1, 2)])
    with pytest.raises(ValueError, match="id"):
        fitted.score_pairs([{"title": "x"}], [{"id": 2}], [])


def test_scoring_no_pairs_gives_no_results(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    assert fitted.score_pairs(catalogue.left, catalogue.right, []) == []


def test_linking_against_an_empty_table_links_nothing(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    assert fitted.link(catalogue.left, []) == []


def test_records_with_nothing_in_common_produce_no_links(fitted: Matcher) -> None:
    left = [{"id": "a", "title": "Varokin camera"}]
    right = [{"id": "b", "title": "Quilmet router"}]
    assert fitted.link(left, right) == []


def test_differently_named_fields_are_compared_through_an_explicit_mapping() -> None:
    cat = build_catalogue(n_families=30, seed=3)
    left = [{"id": r["id"], "name": r["title"], "cost": r["price"]} for r in cat.left]
    right = [
        {"id": r["id"], "label": r["title"], "amount": r["price"]} for r in cat.right
    ]
    schema = Schema(
        [
            FieldSpec("title", kind="name", left="name", right="label"),
            FieldSpec("price", kind="number", left="cost", right="amount"),
        ]
    )
    matcher = Matcher(schema).fit(left, right, cat.train, cat.valid)
    scored = matcher.score_pairs(left, right, cat.test)
    assert _f1(scored, cat.test) >= 0.8


def test_dates_categories_and_codes_take_part_in_matching() -> None:
    cat = build_catalogue(n_families=30, seed=5)
    for side in (cat.left, cat.right):
        for n, r in enumerate(side):
            r["released"] = (
                f"2020-01-{1 + int(str(r['id'])[1:]) % 28:02d}" if n % 5 else None
            )
    schema = Schema(
        [
            FieldSpec("title", kind="name"),
            FieldSpec("sku", kind="code"),
            FieldSpec("category", kind="categorical"),
            FieldSpec("released", kind="date"),
            FieldSpec("never_present", kind="text"),
        ]
    )
    matcher = Matcher(schema).fit(cat.left, cat.right, cat.train, cat.valid)
    scored = matcher.score_pairs(cat.left, cat.right, cat.test)
    assert _f1(scored, cat.test) >= 0.8


def test_a_pair_scores_the_same_alone_as_among_all_the_others(
    catalogue: Catalogue,
) -> None:
    # Every third label flipped, so probabilities spread out instead of saturating.
    def noisy(pairs: list[tuple[str, str, int]]) -> list[tuple[str, str, int]]:
        return [
            (lid, rid, y if k % 3 else 1 - y) for k, (lid, rid, y) in enumerate(pairs)
        ]

    matcher = Matcher(Schema.infer(catalogue.left, catalogue.right)).fit(
        catalogue.left, catalogue.right, noisy(catalogue.train), noisy(catalogue.valid)
    )
    together = matcher.score_pairs(catalogue.left, catalogue.right, catalogue.test)
    assert len({round(s.probability, 6) for s in together}) > 3
    for k, pair in enumerate(catalogue.test):
        (alone,) = matcher.score_pairs(catalogue.left, catalogue.right, [pair])
        assert math.isclose(alone.probability, together[k].probability), pair


@pytest.fixture(scope="module")
def remembering(catalogue: Catalogue) -> Matcher:
    schema = Schema.infer(catalogue.left, catalogue.right)
    matcher = Matcher(schema, target_precision=0.95, known_entities=True)
    return matcher.fit(
        catalogue.left, catalogue.right, catalogue.train, catalogue.valid
    )


def test_a_matcher_told_to_remember_known_entities_does_and_still_matches(
    catalogue: Catalogue, remembering: Matcher
) -> None:
    assert remembering.uses_known_entities
    scored = remembering.score_pairs(catalogue.left, catalogue.right, catalogue.test)
    assert _f1(scored, catalogue.test) >= 0.9
    links = remembering.link(catalogue.left, catalogue.right)
    assert links and all(0.0 <= s.probability <= 1.0 for s in links)


def test_a_remembering_matcher_loads_back_and_scores_identically(
    catalogue: Catalogue, remembering: Matcher, tmp_path: Path
) -> None:
    path = tmp_path / "remembering.pkl"
    remembering.save(path)
    loaded = Matcher.load(path)
    pairs = catalogue.test[:40]
    assert loaded.score_pairs(catalogue.left, catalogue.right, pairs) == (
        remembering.score_pairs(catalogue.left, catalogue.right, pairs)
    )


def test_a_matcher_told_to_forget_does_not_remember(catalogue: Catalogue) -> None:
    matcher = Matcher(
        Schema.infer(catalogue.left, catalogue.right), known_entities=False
    ).fit(catalogue.left, catalogue.right, catalogue.train, catalogue.valid)
    assert not matcher.uses_known_entities
    assert matcher.selection is None


def test_by_default_memory_is_kept_only_when_it_ranks_validation_pairs_better(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    assert fitted.selection is not None
    with_memory, without = fitted.selection
    assert fitted.uses_known_entities == (with_memory > without)


@pytest.fixture(scope="module")
def variants() -> Variants:
    return build_variants()


@pytest.fixture(scope="module")
def flat(variants: Variants) -> Matcher:
    matcher = Matcher(Schema([FieldSpec("record", kind="text")]), known_entities=False)
    return matcher.fit(variants.left, variants.right, variants.train, variants.valid)


def _in_short_lists(
    matcher: Matcher, variants: Variants, *, without_matches: bool, seed: int = 0
) -> list[ScoredPair]:
    """Each test pair scored in lists of itself and three random other listings."""
    rng = random.Random(seed)
    left = {str(r["id"]): r for r in variants.left}
    right = {str(r["id"]): r for r in variants.right}
    out = []
    for lid, rid, _ in variants.test:
        # The match of each record is "R<n>" for "L<n>" and the other way round.
        away = {lid, rid, "R" + lid[1:], "L" + rid[1:]} if without_matches else set()
        others_left = rng.sample(sorted(set(left) - away - {lid}), 3)
        others_right = rng.sample(sorted(set(right) - away - {rid}), 3)
        out += matcher.score_pairs(
            [left[lid], *(left[k] for k in others_left)],
            [right[rid], *(right[k] for k in others_right)],
            [(lid, rid)],
        )
    return out


def test_a_sibling_alone_in_a_short_list_is_not_taken_for_its_match(
    variants: Variants, flat: Matcher
) -> None:
    scored = _in_short_lists(flat, variants, without_matches=True)
    siblings = [s for s, (_, _, y) in zip(scored, variants.test, strict=True) if not y]
    mistaken = sum(s.forced_label for s in siblings)
    assert mistaken <= 0.1 * len(siblings)


def test_a_pair_scores_about_the_same_in_a_short_list_as_in_whole_tables(
    variants: Variants, flat: Matcher
) -> None:
    whole = flat.score_pairs(variants.left, variants.right, variants.test)
    short = _in_short_lists(flat, variants, without_matches=False)
    gaps = [
        abs(s.probability - t.probability) for s, t in zip(whole, short, strict=True)
    ]
    assert sum(gaps) / len(gaps) <= 0.1


def test_without_short_list_training_a_sibling_alone_is_taken_for_its_match(
    variants: Variants, flat: Matcher
) -> None:
    unprepared = Matcher(
        Schema([FieldSpec("record", kind="text")]), known_entities=False, short_lists=0
    ).fit(variants.left, variants.right, variants.train, variants.valid)

    def mistaken(matcher: Matcher) -> int:
        scored = _in_short_lists(matcher, variants, without_matches=True)
        return sum(
            s.forced_label
            for s, (_, _, y) in zip(scored, variants.test, strict=True)
            if not y
        )

    assert mistaken(unprepared) > 2 * mistaken(flat) + 10


def test_a_negative_share_of_short_lists_is_refused() -> None:
    with pytest.raises(ValueError, match="short_lists"):
        Matcher(Schema([FieldSpec("record", kind="text")]), short_lists=-1)


def test_every_probability_rests_on_enough_validation_pairs(
    catalogue: Catalogue, fitted: Matcher
) -> None:
    scored = fitted.score_pairs(catalogue.left, catalogue.right, catalogue.valid)
    support = Counter(round(s.probability, 9) for s in scored)
    assert min(support.values()) >= fitted.min_calibration_points


def test_a_validation_set_with_a_single_match_still_fits(catalogue: Catalogue) -> None:
    (first,) = [p for p in catalogue.valid if p[2]][:1]
    valid = [first, *(p for p in catalogue.valid if not p[2])]
    matcher = Matcher(Schema.infer(catalogue.left, catalogue.right), short_lists=0)
    matcher.fit(catalogue.left, catalogue.right, catalogue.train, valid)
    assert matcher.thresholds.forced <= 1
