# SPDX-License-Identifier: MIT
"""The matcher end to end: fit on labelled pairs, score, link, save and load."""

from __future__ import annotations

import copy
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from _engine_catalogue import (
    Catalogue,
    Listings,
    Variants,
    build_catalogue,
    build_listings,
    build_variants,
)

from joinless.engine import Decision, FieldSpec, Matcher, Schema, ScoredPair
from joinless.engine.blocking import blocking_recall
from joinless.engine.features import monotone_direction
from joinless.engine.matcher import _choose, _Fit, win_share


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
    assert set(fitted.selection) == {"none", "memory"}
    assert fitted.uses_known_entities == (
        fitted.win_shares.get("memory>none", 0.0) >= 0.95
    )


def _fit(blocks: str, ap: float, raw: np.ndarray) -> _Fit:
    chosen = frozenset() if blocks == "none" else frozenset(blocks.split("+"))
    return _Fit(chosen, ap, None, raw)  # type: ignore[arg-type]


def _scores(labels: np.ndarray, noise: float, seed: int) -> np.ndarray:
    return labels + noise * np.random.default_rng(seed).normal(size=len(labels))


LABELS = np.r_[np.ones(50), np.zeros(150)].astype(int)


def test_a_mix_that_ranks_best_but_not_reliably_gives_way_to_the_simpler_one() -> None:
    plain = _scores(LABELS, 1.0, 0)
    hair = plain.copy()
    hair[np.argmax(np.where(LABELS == 1, plain, -np.inf))] += 1e-6
    fits = [_fit("none", 0.80, plain), _fit("memory", 0.81, hair)]
    chosen, shares = _choose(fits, LABELS, seed=0)
    assert chosen.label == "none"
    assert shares["memory>none"] < 0.95


def test_a_mix_is_kept_only_if_it_beats_every_simpler_mix_it_contains() -> None:
    weak, strong = _scores(LABELS, 2.0, 0), _scores(LABELS, 0.3, 1)
    both = strong.copy()
    fits = [
        _fit("none", 0.5, weak),
        _fit("memory", 0.6, weak + 1e-9),
        _fit("classifier", 0.9, strong),
        _fit("memory+classifier", 0.91, both),
    ]
    chosen, shares = _choose(fits, LABELS, seed=0)
    # Both blocks beat none and memory alone reliably, but not the classifier alone.
    assert shares["memory+classifier>none"] == 1.0
    assert shares["memory+classifier>classifier"] == 0.0
    assert chosen.label == "classifier"
    assert shares["classifier>none"] == 1.0


def test_the_simplest_allowed_mix_is_kept_when_nothing_beats_it() -> None:
    plain = _scores(LABELS, 1.0, 0)
    fits = [_fit("memory", 0.7, plain), _fit("memory+classifier", 0.7, plain)]
    chosen, shares = _choose(fits, LABELS, seed=0)
    assert chosen.label == "memory"
    assert shares == {}


def test_scores_that_rank_better_win_on_every_resample_and_equal_ones_on_none() -> None:
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(50), np.zeros(150)].astype(int)
    noise = rng.normal(size=len(labels))
    weak, strong = labels + 2 * noise, labels + 0.2 * noise
    assert win_share(labels, strong, weak, seed=0) == 1.0
    assert win_share(labels, weak, strong, seed=0) == 0.0
    assert win_share(labels, weak, weak.copy(), seed=0) == 0.0


def test_a_ranking_better_by_a_hair_does_not_win_reliably() -> None:
    rng = np.random.default_rng(1)
    labels = np.r_[np.ones(50), np.zeros(150)].astype(int)
    scores = labels + 1.5 * rng.normal(size=len(labels))
    # One negative moved from just above a match to just below it.
    order = np.argsort(-scores)
    k = next(k for k in range(1, len(order)) if labels[order[k - 1]] < labels[order[k]])
    hair = scores.copy()
    hair[order[k - 1]] = scores[order[k]] - 1e-9
    share = win_share(labels, hair, scores, seed=0)
    assert 0.0 < share < 0.95


def test_on_two_pairs_even_a_perfect_ranking_cannot_win_reliably() -> None:
    labels = np.array([1, 0])
    perfect, inverted = np.array([0.9, 0.1]), np.array([0.1, 0.9])
    assert win_share(labels, perfect, inverted, seed=0) < 0.95


def test_lists_labelled_one_pair_per_entity_have_no_entities_to_classify(
    fitted: Matcher,
) -> None:
    # Every product of the catalogue is listed once a side: no entity has the
    # several labelled records a classifier needs.
    assert not fitted.uses_entity_classifier


@pytest.fixture(scope="module")
def listings() -> Listings:
    return build_listings()


def test_new_listings_of_known_products_are_matched_by_which_product_they_are(
    listings: Listings,
) -> None:
    table = listings.records
    schema = Schema.infer(table, table)
    matcher = Matcher(schema, target_precision=0.95).fit(
        table, table, listings.train, listings.valid
    )
    assert matcher.selection is not None
    assert set(matcher.selection) == {
        "none",
        "memory",
        "classifier",
        "memory+classifier",
    }
    chosen = (
        "+".join(
            name
            for name, used in (
                ("memory", matcher.uses_known_entities),
                ("classifier", matcher.uses_entity_classifier),
            )
            if used
        )
        or "none"
    )
    # The mix kept beat every simpler mix it contains reliably, and every mix that
    # ranked the validation pairs better failed against one of its own.
    assert all(
        share >= 0.95
        for key, share in matcher.win_shares.items()
        if key.split(">")[0] == chosen
    )
    for label, ap in matcher.selection.items():
        if ap > matcher.selection[chosen]:
            assert any(
                share < 0.95
                for key, share in matcher.win_shares.items()
                if key.split(">")[0] == label
            )
    told = Matcher(schema, known_entities=False, entity_classifier=True).fit(
        table, table, listings.train, listings.valid
    )
    assert told.uses_entity_classifier and not told.uses_known_entities
    assert told.selection is None
    scored = told.score_pairs(table, table, listings.test)
    assert _f1(scored, listings.test) >= 0.9
    links = told.link(table, table, one_to_one=False)
    assert links and all(0.0 <= s.probability <= 1.0 for s in links)


def test_a_matcher_told_not_to_classify_entities_does_not(
    listings: Listings,
) -> None:
    table = listings.records
    matcher = Matcher(Schema.infer(table, table), entity_classifier=False).fit(
        table, table, listings.train, listings.valid
    )
    assert not matcher.uses_entity_classifier
    assert matcher.selection is not None
    assert set(matcher.selection) == {"none", "memory"}


def test_without_label_memory_the_fit_does_not_depend_on_the_seed() -> None:
    # Over 10,000 training pairs, a classifier that set aside a random share of them
    # to decide when to stop would answer differently for every seed.
    cat = build_catalogue(n_families=120)
    lefts = sorted({p[0] for p in cat.train})
    rights = sorted({p[1] for p in cat.train})
    # Every seventh label flipped, so that scores spread out instead of saturating.
    train = [
        (a, b, int((a[1:] == b[1:]) != (k % 7 == 0)))
        for k, (a, b) in enumerate((a, b) for a in lefts for b in rights)
    ]
    assert len(train) > 10_000
    schema = Schema.infer(cat.left, cat.right)
    scores = [
        [
            s.probability
            for s in Matcher(
                schema,
                known_entities=False,
                entity_classifier=False,
                random_state=seed,
            )
            .fit(cat.left, cat.right, train, cat.valid)
            .score_pairs(cat.left, cat.right, cat.test)
        ]
        for seed in (0, 1)
    ]
    assert scores[0] == scores[1]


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


def test_a_monotone_matcher_never_scores_a_pair_higher_for_more_conflict(
    catalogue: Catalogue,
) -> None:
    schema = Schema.infer(catalogue.left, catalogue.right)
    # Every fifth label flipped: noise a free classifier would bend to fit.
    noisy = [
        (a, b, int(bool(y) != (k % 5 == 0)))
        for k, (a, b, y) in enumerate(catalogue.train)
    ]
    matcher = Matcher(schema, monotone=True, known_entities=True).fit(
        catalogue.left, catalogue.right, noisy, catalogue.valid
    )
    space = matcher.features
    assert space is not None and matcher.classifier is not None
    assert matcher.short is not None and matcher.columns is not None
    rows_left = {str(r["id"]): k for k, r in enumerate(catalogue.left)}
    rows_right = {str(r["id"]): k for k, r in enumerate(catalogue.right)}
    li = np.array([rows_left[str(p[0])] for p in catalogue.valid])
    ri = np.array([rows_right[str(p[1])] for p in catalogue.valid])
    a, b = (
        space.prepare(catalogue.left, "left"),
        space.prepare(catalogue.right, "right"),
    )
    x = np.nan_to_num(space.compute(a, b, li, ri))
    for classifier, kept in (
        (matcher.classifier, matcher.columns),
        (matcher.short.classifier, np.arange(len(space.names))),
    ):
        names = [space.names[k] for k in kept]
        # Label-memory columns, held fixed: only the probed column moves.
        memory = np.zeros((len(x), classifier.n_features_in_ - len(names)))
        base = np.column_stack([x[:, kept], memory])
        grid = np.array([-1.0, 0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 2.0, 5.0])
        for k, name in enumerate(names):
            direction = monotone_direction(name)
            if direction == 0:
                continue
            scores = []
            for value in grid:
                moved = base.copy()
                moved[:, k] = value
                scores.append(classifier.predict_proba(moved)[:, 1])
            steps = direction * np.diff(np.array(scores), axis=0)
            assert (steps >= -1e-12).all(), name


def test_by_default_the_classifier_is_free_to_learn_any_direction(
    fitted: Matcher,
) -> None:
    assert fitted.classifier is not None
    assert fitted.classifier.monotonic_cst is None


def test_without_context_a_pair_scores_the_same_whatever_else_its_lists_hold(
    variants: Variants,
) -> None:
    matcher = Matcher(
        Schema([FieldSpec("record", kind="text")]),
        known_entities=False,
        entity_classifier=False,
        context=False,
    ).fit(variants.left, variants.right, variants.train, variants.valid)
    names = matcher.features.names if matcher.features is not None else []
    assert any(n.startswith("all__context") for n in names)
    first = _in_short_lists(matcher, variants, without_matches=False, seed=0)
    second = _in_short_lists(matcher, variants, without_matches=True, seed=1)
    assert [s.probability for s in first] == [s.probability for s in second]
    whole = matcher.score_pairs(variants.left, variants.right, variants.test)
    assert len({round(s.probability, 6) for s in whole}) > 3


def test_with_context_a_pair_scores_differently_among_different_records(
    variants: Variants, flat: Matcher
) -> None:
    first = _in_short_lists(flat, variants, without_matches=False, seed=0)
    second = _in_short_lists(flat, variants, without_matches=True, seed=1)
    assert [s.probability for s in first] != [s.probability for s in second]
