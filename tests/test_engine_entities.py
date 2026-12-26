# SPDX-License-Identifier: MIT
"""Telling which known entity a record is, learned from the training labels."""

from __future__ import annotations

import numpy as np
import pytest

from joinless.engine import FieldSpec, Schema
from joinless.engine.entities import EntityClassifier, attribute_tokens

SCHEMA = Schema([FieldSpec("title"), FieldSpec("note", kind="text")])

# Three sibling memory kits that differ only in their speed, each listed four times.
FAMILY = {
    "k3200": [
        "Varokin Fury 16GB DDR4 3200MHz kit",
        "Varokin Fury DDR4 3200 16 GB kit",
        "VAROKIN FURY 16GB 3200MHz DDR4",
        "Varokin Fury kit 16GB DDR4-3200",
    ],
    "k3600": [
        "Varokin Fury 16GB DDR4 3600MHz kit",
        "Varokin Fury DDR4 3600 16 GB kit",
        "VAROKIN FURY 16GB 3600MHz DDR4",
        "Varokin Fury kit 16GB DDR4-3600",
    ],
    "router": [
        "Quilmet XR-500 wireless router",
        "Quilmet XR500 router",
        "QUILMET XR 500 wifi router",
        "Quilmet router XR-500 dual band",
    ],
}
NEW: list[dict[str, object]] = [
    {"id": "n1", "title": "Varokin Fury DDR4 16GB 3600 MHz memory kit", "note": "x"},
    {"id": "n2", "title": "Fury 16 GB DDR4 3600 Varokin", "note": "y"},
    {"id": "n3", "title": "Varokin Fury DDR4 16GB 3200 MHz memory kit", "note": "z"},
    {"id": "n4", "title": "Varokin Fury 16GB DDR4 kit odd listing", "note": None},
]


def _tables() -> tuple[list[dict[str, object]], list[tuple[str, str, int]]]:
    records: list[dict[str, object]] = []
    pairs: list[tuple[str, str, int]] = []
    for name, titles in FAMILY.items():
        ids = [f"{name}-{k}" for k in range(len(titles))]
        records += [{"id": i, "title": t, "note": None} for i, t in zip(ids, titles)]
        pairs += [(ids[0], i, 1) for i in ids[1:]]
    pairs += [("k3200-0", "k3600-0", 0), ("k3600-1", "router-1", 0)]
    return records + [dict(r) for r in NEW], pairs


def _rows(table: list[dict[str, object]], ids: list[str]) -> np.ndarray:
    where = {str(r["id"]): k for k, r in enumerate(table)}
    return np.array([where[i] for i in ids], dtype=np.int64)


def _fit(
    pairs: list[tuple[str, str, int]] | None = None, **options: int
) -> tuple[EntityClassifier, list[dict[str, object]]]:
    table, known = _tables()
    known = known if pairs is None else pairs
    classifier = EntityClassifier(SCHEMA, **options).fit(
        table,
        table,
        _rows(table, [p[0] for p in known]),
        _rows(table, [p[1] for p in known]),
        np.array([p[2] for p in known]),
    )
    return classifier, table


def _ask(
    classifier: EntityClassifier,
    table: list[dict[str, object]],
    asked: list[tuple[str, str]],
) -> list[dict[str, float]]:
    a, b = classifier.sides(table, table)
    matrix = classifier.compute(
        a, b, _rows(table, [p[0] for p in asked]), _rows(table, [p[1] for p in asked])
    )
    assert matrix.shape == (len(asked), len(classifier.names))
    return [dict(zip(classifier.names, row.tolist(), strict=True)) for row in matrix]


def test_two_new_listings_of_one_known_entity_are_recognised_as_it() -> None:
    classifier, table = _fit()
    assert classifier.usable
    same, sibling = _ask(classifier, table, [("n1", "n2"), ("n1", "n3")])
    assert same["entity__same_top"] == 1
    assert same["entity__same"] > 0.5
    # A sibling differs from n1 only in its speed, and is still told apart.
    assert sibling["entity__same_top"] == 0
    assert sibling["entity__same"] < same["entity__same"]
    assert sibling["entity__gap_max"] > same["entity__gap_max"]
    assert sibling["entity__profile"] < same["entity__profile"]


def test_a_labelled_record_is_judged_by_a_model_that_never_saw_it() -> None:
    table, known = _tables()
    # An odd listing labelled as the 3600 kit: only its label says so.
    table.append({"id": "odd", "title": "Zeltrix QQ-9 thing", "note": None})
    copy: dict[str, object] = {
        "id": "copy",
        "title": "Zeltrix QQ-9 thing",
        "note": None,
    }
    table.append(copy)
    known = [*known, ("k3600-0", "odd", 1)]
    classifier = EntityClassifier(SCHEMA).fit(
        table,
        table,
        _rows(table, [p[0] for p in known]),
        _rows(table, [p[1] for p in known]),
        np.array([p[2] for p in known]),
    )
    labelled, unseen = _ask(classifier, table, [("odd", "n1"), ("copy", "n1")])
    # Out of fold, nothing in the odd listing's words points to the 3600 kit; a new
    # record with the same words meets the model that learned them.
    assert unseen["entity__same_top"] == 1
    assert labelled["entity__same"] < unseen["entity__same"]


def test_entities_with_too_few_labelled_records_are_not_learned() -> None:
    classifier, _ = _fit(min_members=5)
    assert not classifier.usable
    with pytest.raises(RuntimeError, match="usable"):
        classifier.sides([], [])


def test_a_classifier_learns_no_more_entities_than_it_is_allowed() -> None:
    classifier, table = _fit(max_entities=2)
    assert classifier.usable
    assert len(classifier.entities) == 2
    (row,) = _ask(classifier, table, [("n1", "n2")])
    assert np.isfinite(list(row.values())).all()


def test_classifier_options_are_checked() -> None:
    with pytest.raises(ValueError, match="folds"):
        EntityClassifier(SCHEMA, folds=1)
    with pytest.raises(ValueError, match="min_members"):
        EntityClassifier(SCHEMA, min_members=1)


def test_a_record_with_no_identity_text_is_still_scored() -> None:
    classifier, table = _fit()
    table.append({"id": "blank", "title": None, "note": None})
    (row,) = _ask(classifier, table, [("blank", "n1")])
    assert np.isfinite(list(row.values())).all()


def test_the_classifier_keeps_a_bounded_number_of_weights_per_entity() -> None:
    # One weight per entity and per n-gram: on large lists an unbounded vocabulary
    # would cost gigabytes, so each of the three views keeps its most frequent
    # n-grams only.
    classifier, table = _fit(max_features=20)
    assert classifier.model is not None
    assert classifier.model.coef_.shape == (len(classifier.entities), 60)
    (row,) = _ask(classifier, table, [("n1", "n2")])
    assert np.isfinite(list(row.values())).all()


def test_a_number_written_apart_or_together_is_one_attribute() -> None:
    assert "64gb" in attribute_tokens("kingston 64 gb card")
    assert "64gb" in attribute_tokens("kingston 64gb card")
    assert {"eap115", "115"} <= set(attribute_tokens("tp link eap115"))
    assert "eap115" in attribute_tokens("tp link eap 115")
    assert {"27.5x2.40", "27.5", "2.40"} <= set(attribute_tokens("tyre 27.5x2.40"))
    assert attribute_tokens("hard drive black") == []


# Two cards of one range: the 64GB one always listed with "Select Plus", the 128GB
# one never.
CARDS = {
    "c64": [
        "Kelvo Canvas Select Plus card 64GB",
        "Kelvo Canvas Select Plus 64GB",
        "Canvas Select Plus memory card 64GB Kelvo",
    ],
    "c128": [
        "Kelvo Canvas card 128GB",
        "Kelvo 128GB Canvas",
        "Canvas memory 128GB Kelvo",
    ],
}


def test_a_listing_is_placed_by_its_capacity_more_than_by_its_wording() -> None:
    records: list[dict[str, object]] = []
    pairs: list[tuple[str, str, int]] = []
    for name, titles in CARDS.items():
        ids = [f"{name}-{k}" for k in range(len(titles))]
        records += [{"id": i, "title": t, "note": None} for i, t in zip(ids, titles)]
        pairs += [(ids[0], i, 1) for i in ids[1:]]
    pairs.append(("c64-0", "c128-0", 0))
    # Worded like the 64GB card, and the capacity written apart.
    records.append(
        {"id": "new", "title": "Kelvo Canvas Select Plus card 128 GB", "note": None}
    )
    classifier = EntityClassifier(SCHEMA).fit(
        records,
        records,
        _rows(records, [p[0] for p in pairs]),
        _rows(records, [p[1] for p in pairs]),
        np.array([p[2] for p in pairs]),
    )
    big, small = _ask(classifier, records, [("new", "c128-1"), ("new", "c64-1")])
    assert big["entity__same_top"] == 1
    assert small["entity__same_top"] == 0


def test_lists_without_numbers_are_classified_on_their_words() -> None:
    words = {
        "red": ["Selvo red lamp", "red Selvo lamp", "lamp Selvo red"],
        "blue": ["Selvo blue chair", "blue Selvo chair", "chair Selvo blue"],
    }
    records: list[dict[str, object]] = []
    pairs: list[tuple[str, str, int]] = []
    for name, titles in words.items():
        ids = [f"{name}-{k}" for k in range(len(titles))]
        records += [{"id": i, "title": t, "note": None} for i, t in zip(ids, titles)]
        pairs += [(ids[0], i, 1) for i in ids[1:]]
    pairs.append(("red-0", "blue-0", 0))
    records.append({"id": "new", "title": "Selvo lamp in red", "note": None})
    classifier = EntityClassifier(SCHEMA).fit(
        records,
        records,
        _rows(records, [p[0] for p in pairs]),
        _rows(records, [p[1] for p in pairs]),
        np.array([p[2] for p in pairs]),
    )
    assert classifier.attributes is None
    (row,) = _ask(classifier, records, [("new", "red-1")])
    assert row["entity__same_top"] == 1


def test_two_fits_with_one_seed_describe_pairs_identically() -> None:
    # The matcher's choices and thresholds rest on these features: a fit that
    # changed from run to run would change answers without any change of data.
    first, table = _fit()
    second, _ = _fit()
    asked = [("n1", "n2"), ("n1", "n3"), ("k3200-1", "n4")]
    assert _ask(first, table, asked) == _ask(second, table, asked)
