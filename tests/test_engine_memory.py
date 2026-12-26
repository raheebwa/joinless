# SPDX-License-Identifier: MIT
"""What the training labels teach about records the matcher meets again."""

from __future__ import annotations

import numpy as np
import pytest

from joinless.engine import FieldSpec, Schema
from joinless.engine.memory import KnownEntities

SCHEMA = Schema([FieldSpec("title"), FieldSpec("note", kind="text")])

LEFT = [
    {"id": "a1", "title": "Varokin AB-100 compact camera", "note": "x"},
    {"id": "a2", "title": "Varokin AB-100 compact camera black", "note": "y"},
    {"id": "b1", "title": "Quilmet XR-500 router", "note": "z"},
    {"id": "b2", "title": "Quilmet XR-500 wireless router", "note": "w"},
]
RIGHT = [
    {"id": "r1", "title": "VAROKIN AB100 camera", "note": None},
    {"id": "r2", "title": "Varokin AB 100 compact cam", "note": None},
    {"id": "s1", "title": "QUILMET XR500 router", "note": None},
    {"id": "s2", "title": "Quilmet XR 500 router wireless", "note": None},
]
# Known: a1-r1 and b1-s1 match, a1-s1 does not.
KNOWN = [("a1", "r1", 1), ("b1", "s1", 1), ("a1", "s1", 0)]


def _rows(records: list[dict[str, object]], ids: list[str]) -> np.ndarray:
    where = {str(r["id"]): k for k, r in enumerate(records)}
    return np.array([where[i] for i in ids], dtype=np.int64)


def _known(
    known: list[tuple[str, str, int]],
    asked: list[tuple[str, str]],
    left: list[dict[str, object]] = LEFT,
    right: list[dict[str, object]] = RIGHT,
) -> list[dict[str, float]]:
    entities = KnownEntities(SCHEMA).fit(left, right)
    a, b = entities.sides(left, right)
    memory = entities.remember(
        a,
        b,
        _rows(left, [k[0] for k in known]),
        _rows(right, [k[1] for k in known]),
        np.array([k[2] for k in known]),
    )
    matrix = entities.compute(
        memory,
        a,
        b,
        _rows(left, [p[0] for p in asked]),
        _rows(right, [p[1] for p in asked]),
    )
    assert matrix.shape == (len(asked), len(entities.names))
    return [dict(zip(entities.names, row.tolist(), strict=True)) for row in matrix]


def test_new_records_resembling_one_known_entity_are_recognised_as_it() -> None:
    same, other = _known(KNOWN, [("a2", "r2"), ("a2", "s2")])
    assert same["known__same_top"] == 1
    assert other["known__same_top"] == 0
    assert same["known__joint"] > other["known__joint"]
    assert same["known__soft"] > other["known__soft"]
    assert other["known__apart_top"] == 1
    assert same["known__apart_top"] == 0


def test_records_never_labelled_carry_no_direct_evidence() -> None:
    (row,) = _known(KNOWN, [("a2", "r2")])
    for name in ("linked", "left_linked", "right_linked", "linked_elsewhere"):
        assert row[f"known__{name}"] == 0


def test_a_known_match_and_a_record_already_linked_elsewhere_are_told_apart() -> None:
    known, elsewhere = _known(KNOWN, [("a1", "r1"), ("b1", "r1")])
    assert known["known__linked"] == 1
    assert known["known__linked_elsewhere"] == 0
    assert elsewhere["known__linked"] == 0
    assert elsewhere["known__left_linked"] == elsewhere["known__right_linked"] == 1
    assert elsewhere["known__linked_elsewhere"] == 1
    (refused,) = _known(KNOWN, [("a1", "s1")])
    assert refused["known__known_non_match"] == 1


def test_a_pair_is_never_its_own_evidence() -> None:
    (row,) = _known([("a1", "r1", 1)], [("a1", "r1")])
    # The only known match is the pair itself; with both of its records set aside
    # there is no neighbour left to vouch for it.
    assert row["known__same_top"] == 0
    assert row["known__joint"] == 0


def test_without_any_labelled_record_nothing_is_known() -> None:
    (row,) = _known([], [("a2", "r2")])
    assert row["known__best_left"] == row["known__best_right"] == 0
    assert row["known__same_top"] == row["known__soft"] == 0


def test_a_record_found_on_both_sides_under_one_id_is_one_record() -> None:
    table = [dict(r) for r in LEFT]
    rows = _known(
        [("a1", "a2", 1)], [("a2", "a1"), ("a1", "b1")], left=table, right=table
    )
    assert rows[0]["known__linked"] == 1
    assert rows[1]["known__left_linked"] == 1
    assert rows[1]["known__right_linked"] == 0


def test_records_without_identity_fields_fall_back_to_every_string_field() -> None:
    schema = Schema([FieldSpec("note", kind="text"), FieldSpec("p", kind="number")])
    left = [{"id": "x", "note": "a long note about cameras", "p": 1}]
    right = [{"id": "y", "note": "a long note about cameras", "p": 2}]
    entities = KnownEntities(schema).fit(left, right)
    a, b = entities.sides(left, right)
    one = np.zeros(1, dtype=np.int64)
    memory = entities.remember(a, b, one, one, np.ones(1))
    (row,) = entities.compute(memory, a, b, one, one)
    assert row[entities.names.index("known__linked")] == 1


def test_training_pairs_are_described_without_their_own_label() -> None:
    entities = KnownEntities(SCHEMA).fit(LEFT, RIGHT)
    a, b = entities.sides(LEFT, RIGHT)
    li = _rows(LEFT, [k[0] for k in KNOWN])
    ri = _rows(RIGHT, [k[1] for k in KNOWN])
    labels = np.array([k[2] for k in KNOWN])
    matrix = entities.cross_fitted(a, b, li, ri, labels, folds=3, dropout=0.0, seed=0)
    linked = matrix[:, entities.names.index("known__linked")]
    # Each pair is in a fold of its own here, so no pair sees its own link.
    assert linked.tolist() == [0, 0, 0]


def test_dropout_hides_direct_evidence_from_that_share_of_training_pairs() -> None:
    entities = KnownEntities(SCHEMA).fit(LEFT, RIGHT)
    a, b = entities.sides(LEFT, RIGHT)
    n = 400
    li = np.zeros(n, dtype=np.int64)
    ri = np.zeros(n, dtype=np.int64)
    labels = np.ones(n)
    kept = entities.cross_fitted(a, b, li, ri, labels, folds=2, dropout=0.0, seed=1)
    dropped = entities.cross_fitted(a, b, li, ri, labels, folds=2, dropout=0.5, seed=1)
    column = entities.names.index("known__linked")
    assert kept[:, column].mean() == 1
    assert 0.35 < dropped[:, column].mean() < 0.65


def test_cross_fitting_needs_at_least_two_folds() -> None:
    entities = KnownEntities(SCHEMA).fit(LEFT, RIGHT)
    a, b = entities.sides(LEFT, RIGHT)
    one = np.zeros(1, dtype=np.int64)
    with pytest.raises(ValueError, match="folds"):
        entities.cross_fitted(a, b, one, one, np.ones(1), folds=1)


def test_matches_chained_through_shared_records_form_one_entity() -> None:
    chain = [("a1", "r1", 1), ("a2", "r1", 1), ("a2", "r2", 1), ("b1", "s1", 0)]
    (row,) = _known(chain, [("a1", "r2")])
    assert row["known__linked"] == 1
