# SPDX-License-Identifier: MIT
"""A value kept in its own field on one side, and written inside other text on the other."""

from __future__ import annotations

import math

import numpy as np

from joinless.engine import FieldSpec, Schema
from joinless.engine.features import FeatureSpace

PRODUCT = Schema(
    [
        FieldSpec("title", kind="text"),
        FieldSpec("brand", kind="name"),
        FieldSpec("modelno", kind="code"),
    ]
)


def _rows(
    schema: Schema, left: list[dict[str, object]], right: list[dict[str, object]]
) -> list[dict[str, float]]:
    space = FeatureSpace(schema).fit(left, right)
    a, b = space.prepare(left, "left"), space.prepare(right, "right")
    li = np.repeat(np.arange(len(left)), len(right))
    ri = np.tile(np.arange(len(right)), len(left))
    matrix = space.compute(a, b, li, ri)
    return [dict(zip(space.names, row.tolist(), strict=True)) for row in matrix]


def test_a_model_number_written_in_the_other_sides_title_is_found() -> None:
    (row,) = _rows(
        PRODUCT,
        [{"id": 1, "title": "camera kit", "brand": "Varokin", "modelno": "AB-123"}],
        [{"id": 2, "title": "Varokin AB 123 camera kit", "brand": None}],
    )
    assert row["modelno__found_in_other_max"] == 1
    assert row["brand__found_in_other_max"] == 1


def test_a_value_the_other_record_never_mentions_is_not_found() -> None:
    found, absent = _rows(
        PRODUCT,
        [{"id": 1, "title": "camera", "brand": "Varokin", "modelno": "AB-123"}],
        [
            {"id": 2, "title": "Varokin camera", "brand": None, "modelno": "AB123"},
            {"id": 3, "title": "Quilmet camera", "brand": None, "modelno": "XR-9"},
        ],
    )
    assert found["modelno__found_in_other_min"] == 1
    assert absent["modelno__found_in_other_max"] == 0
    assert absent["brand__found_in_other_min"] == 0


def test_found_one_way_only_shows_as_the_larger_and_not_the_smaller() -> None:
    (row,) = _rows(
        PRODUCT,
        [{"id": 1, "title": "camera", "modelno": "AB-123"}],
        [{"id": 2, "title": "Varokin AB123 camera", "modelno": "XR-9"}],
    )
    assert row["modelno__found_in_other_min"] == 0
    assert row["modelno__found_in_other_max"] == 1


def test_a_missing_or_one_letter_value_is_unknown_rather_than_absent() -> None:
    missing, short = _rows(
        PRODUCT,
        [{"id": 1, "title": "Varokin camera", "brand": None, "modelno": None}],
        [
            {"id": 2, "title": "Varokin camera", "brand": None, "modelno": None},
            {"id": 3, "title": "Varokin camera", "brand": "v", "modelno": None},
        ],
    )
    assert math.isnan(missing["brand__found_in_other_max"])
    assert math.isnan(short["brand__found_in_other_max"])


def test_one_side_found_and_the_other_unknown_reads_as_found() -> None:
    (row,) = _rows(
        PRODUCT,
        [{"id": 1, "title": "Varokin camera", "brand": "Varokin", "modelno": None}],
        [{"id": 2, "title": "Varokin camera", "brand": None, "modelno": None}],
    )
    assert row["brand__found_in_other_min"] == 1
    assert row["brand__found_in_other_max"] == 1


def test_long_text_fields_are_not_looked_for_inside_other_text() -> None:
    (row,) = _rows(
        PRODUCT,
        [{"id": 1, "title": "Varokin camera", "modelno": "AB-1"}],
        [{"id": 2, "title": "Varokin camera", "modelno": "AB-1"}],
    )
    assert "title__found_in_other_max" not in row
