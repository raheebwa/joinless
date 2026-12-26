# SPDX-License-Identifier: MIT
"""What the pair features say about two records."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from joinless.engine import FieldSpec, Schema
from joinless.engine.features import FeatureSpace, monotone_direction


def _features(
    schema: Schema,
    left: Sequence[Mapping[str, object]],
    right: Sequence[Mapping[str, object]],
) -> list[dict[str, float]]:
    space = FeatureSpace(schema).fit(left, right)
    a, b = space.prepare(left, "left"), space.prepare(right, "right")
    li = np.repeat(np.arange(len(left)), len(right))
    ri = np.tile(np.arange(len(right)), len(left))
    matrix = space.compute(a, b, li, ri)
    assert matrix.shape == (len(li), len(space.names))
    return [dict(zip(space.names, row.tolist(), strict=True)) for row in matrix]


TITLE = Schema([FieldSpec("title", kind="name")])


def test_a_shared_model_number_is_seen_and_a_different_one_is_a_conflict() -> None:
    same, other = _features(
        TITLE,
        [{"id": 1, "title": "Varokin AB-123 camera"}],
        [
            {"id": 2, "title": "VAROKIN camera AB123"},
            {"id": 3, "title": "Varokin AB-124 camera"},
        ],
    )
    assert same["title__code_shared"] >= 1
    assert same["title__code_conflict"] == 0
    assert other["title__code_shared"] == 0
    assert other["title__code_conflict"] == 1


def test_a_model_number_moved_to_another_field_still_meets_across_fields() -> None:
    schema = Schema([FieldSpec("title"), FieldSpec("description", kind="text")])
    (row,) = _features(
        schema,
        [{"id": 1, "title": "Quilmet router XR500", "description": None}],
        [{"id": 2, "title": "Quilmet router", "description": "the XR-500 router"}],
    )
    assert row["title__code_empty"] == 1
    assert row["all__code_equal"] == 1


def test_identical_values_score_as_identical_on_every_similarity() -> None:
    (row,) = _features(
        TITLE,
        [{"id": 1, "title": "Ostrelo drive"}],
        [{"id": 2, "title": "ostrelo DRIVE"}],
    )
    for name in (
        "exact",
        "jw",
        "token_set",
        "token_jaccard",
        "tfidf_word",
        "tfidf_char",
    ):
        assert math.isclose(row[f"title__{name}"], 1.0, rel_tol=1e-5), name
    assert math.isclose(row["title__idf_jaccard"], 1.0, rel_tol=1e-5)


def test_a_missing_value_is_flagged_and_leaves_its_similarities_unknown() -> None:
    (row,) = _features(
        TITLE, [{"id": 1, "title": "Ostrelo drive"}], [{"id": 2, "title": "  "}]
    )
    assert row["title__missing_left"] == 0
    assert row["title__missing_right"] == 1
    assert math.isnan(row["title__jw"])
    assert math.isnan(row["title__code_conflict"])


def test_numbers_compare_by_relative_difference_and_dates_by_days() -> None:
    schema = Schema([FieldSpec("price", kind="number"), FieldSpec("day", kind="date")])
    (row,) = _features(
        schema,
        [{"id": 1, "price": "$100", "day": "2020-01-01"}],
        [{"id": 2, "price": 90, "day": "2020-01-11"}],
    )
    assert math.isclose(row["price__rel_diff"], 0.1)
    assert row["day__days"] == 10
    assert row["day__same_year"] == 1
    assert math.isnan(row["all__exact"])


def test_unreadable_numbers_are_missing_rather_than_errors() -> None:
    schema = Schema([FieldSpec("price", kind="number")])
    (row,) = _features(schema, [{"id": 1, "price": "call us"}], [{"id": 2, "price": 5}])
    assert row["price__missing_left"] == 1
    assert math.isnan(row["price__rel_diff"])


def test_codes_compare_without_their_separators_and_by_containment() -> None:
    schema = Schema([FieldSpec("sku", kind="code")])
    exact, contained = _features(
        schema,
        [{"id": 1, "sku": "AB-123"}],
        [{"id": 2, "sku": "ab123"}, {"id": 3, "sku": "AB123/B"}],
    )
    assert exact["sku__exact"] == 1
    assert contained["sku__exact"] == 0
    assert contained["sku__contains"] == 1


def test_a_categorical_field_compares_by_equality() -> None:
    schema = Schema([FieldSpec("category", kind="categorical")])
    same, other = _features(
        schema,
        [{"id": 1, "category": "Camera"}],
        [{"id": 2, "category": "camera"}, {"id": 3, "category": "router"}],
    )
    assert (same["category__exact"], other["category__exact"]) == (1, 0)


def test_a_field_never_present_in_fitting_still_yields_its_features() -> None:
    schema = Schema([FieldSpec("title"), FieldSpec("note", kind="text")])
    (row,) = _features(
        schema, [{"id": 1, "title": "a b"}], [{"id": 2, "title": "a c", "note": None}]
    )
    assert row["note__missing_left"] == row["note__missing_right"] == 1
    assert "note__tfidf_word" not in row


def test_words_and_quantities_found_on_one_side_only_are_counted_per_side() -> None:
    (row,) = _features(
        TITLE,
        [{"id": 1, "title": "Varokin drive 500GB"}],
        [{"id": 2, "title": "Varokin drive 1TB 2 pack"}],
    )
    # 500gb is unmatched on the left; 1000gb and 2 on the right.
    assert (row["title__num_unmatched_min"], row["title__num_unmatched_max"]) == (1, 2)
    # "500gb" left; "1tb", "2", "pack" right.
    assert row["title__token_unmatched_min"] == 1
    assert row["title__token_unmatched_max"] == 3


def test_quantities_in_one_unit_that_differ_are_a_conflict_whatever_the_price() -> None:
    capacity, size, same = _features(
        TITLE,
        [
            {"id": 1, "title": "Varokin player 8GB silver 149.00"},
        ],
        [
            {"id": 2, "title": "Varokin player 16 GB silver 149.00"},
            {"id": 3, "title": "Varokin player 52 inch silver 199.00"},
            {"id": 4, "title": "Varokin player 8 gb silver 99.00"},
        ],
    )
    assert capacity["title__qty_conflict"] == 1
    assert capacity["title__qty_agree"] == 0
    # No unit stated on both sides: nothing to disagree about.
    assert size["title__qty_units_shared"] == 0
    assert size["title__qty_conflict"] == 0
    assert same["title__qty_conflict"] == 0
    assert same["title__qty_agree"] == 1
    assert same["all__qty_agree"] == 1


def test_a_quantity_rounded_on_one_side_is_no_conflict() -> None:
    rounded, other = _features(
        TITLE,
        [{"id": 1, "title": "Varokin camera 10.1 megapixels 2.7in"}],
        [
            {"id": 2, "title": "Varokin camera 10 megapixel 2.7 inch"},
            {"id": 3, "title": "Varokin camera 10.1 megapixels 2.5in"},
        ],
    )
    assert (rounded["title__qty_agree"], rounded["title__qty_conflict"]) == (2, 0)
    assert (other["title__qty_agree"], other["title__qty_conflict"]) == (1, 1)


def test_quantity_features_are_unknown_for_a_missing_value() -> None:
    (row,) = _features(
        Schema([FieldSpec("title", kind="name"), FieldSpec("note", kind="text")]),
        [{"id": 1, "title": "Varokin player 8GB", "note": None}],
        [{"id": 2, "title": "Varokin player 8GB", "note": "16GB"}],
    )
    assert math.isnan(row["note__qty_conflict"])
    assert row["all__qty_conflict"] == 0
    assert row["all__qty_agree"] == 1


def test_an_unmatched_rare_word_weighs_more_than_an_unmatched_common_one() -> None:
    common = [{"id": i, "title": f"Ostrelo item{i} edition"} for i in range(3, 12)]
    rows = _features(
        TITLE,
        [{"id": 1, "title": "Ostrelo drive"}, *common],
        [
            {"id": 2, "title": "Ostrelo drive edition"},
            {"id": 0, "title": "Ostrelo drive quasar"},
        ],
    )
    plain, rare = rows[0], rows[1]
    assert plain["title__idf_unmatched_min"] == 0
    assert 0 < plain["title__idf_unmatched_max"] < rare["title__idf_unmatched_max"]
    assert plain["title__idf_unmatched_top_max"] < rare["title__idf_unmatched_top_max"]
    assert rare["title__idf_unmatched_top_min"] == 0


def test_identical_values_leave_nothing_unmatched() -> None:
    (row,) = _features(
        TITLE,
        [{"id": 1, "title": "Ostrelo drive"}],
        [{"id": 2, "title": "ostrelo drive"}],
    )
    for name in ("token", "code", "num"):
        assert row[f"title__{name}_unmatched_max"] == 0
    assert row["title__idf_unmatched_max"] == row["title__idf_unmatched_top_max"] == 0


def test_a_model_number_one_character_away_is_a_near_miss_not_a_match() -> None:
    sibling, unrelated, same = _features(
        TITLE,
        [{"id": 1, "title": "Varokin AB-1234 camera"}],
        [
            {"id": 2, "title": "Varokin AB-1235 camera"},
            {"id": 3, "title": "Varokin XQ-9 camera"},
            {"id": 4, "title": "Varokin camera AB1234"},
        ],
    )
    assert sibling["title__code_near_miss"] > 0.8
    assert sibling["title__code_digit_conflict"] == 1
    assert unrelated["title__code_near_miss"] < 0.5
    assert unrelated["title__code_digit_conflict"] == 0
    assert sibling["title__code_best"] == sibling["title__code_near_miss"]
    assert same["title__code_best"] == 1
    assert same["title__code_near_miss"] == same["title__code_digit_conflict"] == 0


def test_near_misses_are_unknown_when_a_side_has_no_model_number() -> None:
    (row,) = _features(
        TITLE,
        [{"id": 1, "title": "Varokin AB-1234 camera"}],
        [{"id": 2, "title": "Varokin camera"}],
    )
    assert math.isnan(row["title__code_best"])
    assert math.isnan(row["title__code_near_miss"])
    assert math.isnan(row["title__code_digit_conflict"])


def _pair(
    rows: list[dict[str, float]], n_right: int, i: int, j: int
) -> dict[str, float]:
    return rows[i * n_right + j]


def test_a_pair_beaten_by_a_closer_alternative_has_a_negative_margin() -> None:
    left = [{"id": "a", "title": "Varokin compact camera AB-100 silver"}]
    right = [
        {"id": "x", "title": "Varokin compact camera AB-100 silver"},
        {"id": "y", "title": "Varokin compact camera AB-100"},
    ]
    rows = _features(TITLE, left, right)
    best, beaten = _pair(rows, 2, 0, 0), _pair(rows, 2, 0, 1)
    assert best["all__context_char_left"] > 0
    assert beaten["all__context_char_left"] < 0
    assert beaten["all__context_word_left"] < 0
    # Each right record has only one left record: it has no alternative, and its
    # margin is unknown rather than as large as a margin can be.
    assert math.isnan(beaten["all__context_char_right"])
    assert beaten["all__context_char_min"] == beaten["all__context_char_left"]
    assert beaten["all__context_char_max"] == beaten["all__context_char_left"]


def test_a_record_is_not_its_own_alternative_when_a_table_meets_itself() -> None:
    table = [
        {"id": "a", "title": "Varokin compact camera AB-100 silver"},
        {"id": "b", "title": "Varokin compact camera AB-100 black"},
        {"id": "c", "title": "Varokin compact router"},
    ]
    rows = _features(TITLE, table, [dict(r) for r in table])
    pair = _pair(rows, 3, 0, 1)
    assert pair["all__context_char_min"] > 0
    assert pair["all__context_alternatives_min"] == 1


def test_records_sharing_only_an_id_are_still_alternatives() -> None:
    left = [
        {"id": "a", "title": "Varokin compact camera AB-100 silver"},
        {"id": "b", "title": "Quilmet router"},
    ]
    right = [
        {"id": "a", "title": "Varokin compact camera AB-100 silver 2020"},
        {"id": "b", "title": "Varokin compact camera AB-100 black"},
    ]
    rows = _features(TITLE, left, right)
    assert _pair(rows, 2, 0, 1)["all__context_char_left"] < 0


def test_one_prepared_table_met_with_two_others_keeps_their_contexts_apart() -> None:
    left = [{"id": "a", "title": "Varokin compact camera AB-100 silver"}]
    crowded = [
        {"id": "x", "title": "Varokin compact camera AB-100 silver"},
        {"id": "y", "title": "Varokin compact camera AB-100"},
    ]
    lonely = [{"id": "y", "title": "Varokin compact camera AB-100"}]
    space = FeatureSpace(TITLE).fit(left, crowded)
    a = space.prepare(left, "left")
    pair = np.zeros(1, dtype=np.int64)
    column = space.names.index("all__context_char_left")
    space.compute(a, space.prepare(crowded, "right"), pair, pair + 1)
    after = space.compute(a, space.prepare(lonely, "right"), pair, pair)
    fresh = space.compute(
        space.prepare(left, "left"), space.prepare(lonely, "right"), pair, pair
    )
    assert math.isnan(after[0, column]) and math.isnan(fresh[0, column])


def test_the_neighbourhood_also_looks_at_names_alone() -> None:
    schema = Schema([FieldSpec("title"), FieldSpec("about", kind="text")])
    shared_a = "ships worldwide from our warehouse with tracked delivery included"
    shared_b = "refurbished stock tested by engineers with a full year of cover"
    left = [
        {"id": 1, "title": "varokin camera", "about": shared_a},
        {"id": 2, "title": "quilmet router", "about": shared_b},
    ]
    right = [
        {"id": 3, "title": "varokin camera", "about": shared_b},
        {"id": 4, "title": "quilmet router", "about": shared_a},
    ]
    space = FeatureSpace(schema).fit(left, right)
    li, ri = space.neighbourhood(
        space.prepare(left, "left"), space.prepare(right, "right"), top_k=1
    )
    assert {(0, 0), (1, 1)} <= set(zip(li.tolist(), ri.tolist(), strict=True))


def test_a_pair_alone_in_its_lists_has_no_margin_rather_than_a_maximal_one() -> None:
    (row,) = _features(
        TITLE,
        [{"id": "a", "title": "Varokin compact camera 8GB silver"}],
        [{"id": "x", "title": "Varokin compact camera 16GB silver"}],
    )
    margins = [v for k, v in row.items() if k.startswith("all__context_char")]
    assert margins and all(math.isnan(v) for v in margins)
    assert row["all__context_alternatives_min"] == 0
    assert row["all__context_alternatives_max"] == 0


def test_the_context_says_how_many_alternatives_each_record_had() -> None:
    left = [{"id": "a", "title": "Varokin compact camera AB-100 silver"}]
    right = [
        {"id": "x", "title": "Varokin compact camera AB-100 silver"},
        {"id": "y", "title": "Varokin compact camera AB-100"},
        {"id": "z", "title": "Varokin compact camera AB-200"},
    ]
    rows = _features(TITLE, left, right)
    # The left record has the two other right records; each right record has none.
    assert rows[0]["all__context_alternatives_min"] == 0
    assert rows[0]["all__context_alternatives_max"] == 2


def test_a_record_with_no_candidate_at_all_has_no_margin() -> None:
    space = FeatureSpace(TITLE).fit(
        [{"id": "a", "title": "Varokin camera"}], [{"id": "x", "title": "Quilmet"}]
    )
    a = space.prepare([{"id": "a", "title": "Varokin camera"}], "left")
    b = space.prepare(
        [{"id": "x", "title": "Quilmet router"}, {"id": "y", "title": "Quilmet"}],
        "right",
    )
    pair = np.zeros(1, dtype=np.int64)
    row = dict(zip(space.names, space.compute(a, b, pair, pair)[0], strict=True))
    assert math.isnan(row["all__context_char_left"])
    assert row["all__context_alternatives_max"] == 0


CATALOGUE = Schema([FieldSpec("title", kind="name"), FieldSpec("price", kind="number")])
LEFT = [
    {"id": f"l{k}", "title": f"Varokin {noun} AB-{k}00 {colour}", "price": 10 + k}
    for k, (noun, colour) in enumerate(
        [
            ("camera", "silver"),
            ("camera", "black"),
            ("router", "white"),
            ("drive", "silver"),
            ("monitor", "black"),
            ("camera", "blue"),
        ]
    )
]
RIGHT = [
    {"id": f"r{k}", "title": t, "price": p}
    for k, (t, p) in enumerate(
        [
            ("VAROKIN camera AB 100 silver", 10),
            ("Varokin camera AB-100", 11),
            ("Varokin router AB200 white", None),
            ("Varokin drive AB-300", 13),
            ("Quilmet monitor", 14),
        ]
    )
]


def test_a_sub_list_cut_from_prepared_tables_compares_as_if_prepared_alone() -> None:
    space = FeatureSpace(CATALOGUE).fit(LEFT, RIGHT)
    a, b = space.prepare(LEFT, "left"), space.prepare(RIGHT, "right")
    keep_left, keep_right = np.array([5, 0, 3]), np.array([3, 1])
    cut_a, cut_b = a.subset(keep_left), b.subset(keep_right)
    alone_a = space.prepare([LEFT[k] for k in keep_left], "left")
    alone_b = space.prepare([RIGHT[k] for k in keep_right], "right")
    li = np.repeat(np.arange(3), 2)
    ri = np.tile(np.arange(2), 3)
    cut = space.compute(cut_a, cut_b, li, ri)
    alone = space.compute(alone_a, alone_b, li, ri)
    assert cut.shape == alone.shape
    assert np.allclose(cut, alone, equal_nan=True)
    # The whole tables are untouched by the cut: their context is their own.
    whole = space.compute(a, b, keep_left[li], keep_right[ri])
    assert not np.allclose(whole, cut, equal_nan=True)


def test_a_pair_read_alone_is_as_if_its_tables_held_only_its_two_records() -> None:
    space = FeatureSpace(CATALOGUE).fit(LEFT, RIGHT)
    a, b = space.prepare(LEFT, "left"), space.prepare(RIGHT, "right")
    li, ri = np.array([0, 1, 2, 5]), np.array([0, 1, 2, 0])
    read_alone = space.alone(space.compute(a, b, li, ri))
    for k, (i, j) in enumerate(zip(li, ri, strict=True)):
        pair = np.zeros(1, dtype=np.int64)
        alone = space.compute(
            a.subset(np.array([i])), b.subset(np.array([j])), pair, pair
        )
        assert np.allclose(read_alone[k], alone[0], equal_nan=True)


def test_the_context_says_how_many_records_each_list_held() -> None:
    rows = _features(CATALOGUE, LEFT, RIGHT[:2])
    assert {r["all__context_records_min"] for r in rows} == {2}
    assert {r["all__context_records_max"] for r in rows} == {6}


def test_similarities_rise_with_a_match_and_conflicts_fall_and_the_rest_is_free() -> (
    None
):
    schema = Schema([FieldSpec("title", kind="name"), FieldSpec("price", "number")])
    rows = [{"id": 1, "title": "Varokin AB-123 8GB", "price": 1}]
    names = FeatureSpace(schema).fit(rows, rows).names
    directions = {name: monotone_direction(name) for name in names}
    assert set(directions.values()) == {-1, 0, 1}
    for rising in ("title__tfidf_char", "all__code_shared", "all__context_char_min"):
        assert directions[rising] == 1
    for falling in ("all__qty_conflict", "title__code_conflict", "price__rel_diff"):
        assert directions[falling] == -1
    for free in (
        "title__missing_left",
        "title__code_near_miss",
        "all__qty_units_shared",
    ):
        assert directions[free] == 0
    assert directions["all__context_alternatives_min"] == 0
