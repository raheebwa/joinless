# SPDX-License-Identifier: MIT
"""Which fields the engine compares, and how it decides what each field is."""

from __future__ import annotations

import pytest

from joinless.engine import FieldSpec, Schema


def _records(**columns: list[object]) -> list[dict[str, object]]:
    n = len(next(iter(columns.values())))
    return [{"id": i, **{k: v[i] for k, v in columns.items()}} for i in range(n)]


def test_inference_picks_a_kind_for_each_shared_field_from_its_values() -> None:
    long = "a long free text description that goes on about the item in many words"
    left = _records(
        title=["Varokin camera", "Quilmet router", "Ostrelo drive", "Zundrel mouse"],
        description=[long + " one", long + " two", None, long + " four"],
        price=["$10.00", "12", "n/a", "13.5"],
        released=["2020-01-02", "2021-02-03", "2019-05-06", "2018-07-08"],
        sku=["AB-123", "CD456", "EF-789", "GH12"],
        category=["camera", "router", "drive", "camera"],
        left_only=["x", "y", "z", "w"],
    )
    right = _records(
        title=["VAROKIN Camera", "Quilmet Router X", "Ostrelo Drive", "Zundrel Mouse"],
        description=[long, long, long, long],
        price=[10, 12.5, 11, None],
        released=["2020-01-02", "2021-02-03", "2019-05-06", "2018-07-08"],
        sku=["AB123", "CD-456", "EF789", "GH-12"],
        category=["camera", "router", "router", "drive"],
    )

    schema = Schema.infer(left, right)

    assert {f.name: f.kind for f in schema.fields} == {
        "title": "name",
        "description": "text",
        "price": "number",
        "released": "date",
        "sku": "code",
        "category": "categorical",
    }


def test_inference_never_includes_the_id_field() -> None:
    schema = Schema.infer(_records(title=["a b"]), _records(title=["a c"]))
    assert [f.name for f in schema.fields] == ["title"]


def test_a_field_with_no_values_on_either_side_is_inferred_as_a_name() -> None:
    schema = Schema.infer(_records(note=[None, ""]), _records(note=[None]))
    assert schema.fields[0].kind == "name"


def test_fields_with_different_names_on_each_side_can_be_paired_explicitly() -> None:
    spec = FieldSpec("title", kind="name", left="name", right="product_title")
    assert (spec.left, spec.right) == ("name", "product_title")


def test_a_field_spec_reads_its_own_name_on_both_sides_by_default() -> None:
    spec = FieldSpec("title")
    assert (spec.kind, spec.left, spec.right) == ("name", "title", "title")


def test_an_unknown_field_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="kind"):
        FieldSpec("title", kind="colour")


def test_a_schema_needs_at_least_one_field_and_unique_names() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Schema([])
    with pytest.raises(ValueError, match="duplicate"):
        Schema([FieldSpec("a"), FieldSpec("a", left="b")])


def test_inference_with_no_shared_fields_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Schema.infer(_records(a=["x"]), _records(b=["y"]))
