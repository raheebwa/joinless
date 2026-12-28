# SPDX-License-Identifier: MIT
"""Evidence: what two rows have in common, on any schema, with nothing invented."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from joinless.engine.compare import (
    GENERAL,
    RANKED,
    RIVALRY,
    Comparer,
    Confirmed,
    Field,
    Rivals,
    Role,
    Schema,
    codes,
    day,
    evidence_names,
    infer_schema,
    normalise,
    number,
    quantities,
)
from joinless.engine.types import Row

PRODUCTS = Schema(
    (
        Field("name", "title", Role.TITLE),
        Field("maker", "brand", Role.TEXT),
        Field("model", "mpn", Role.CODE),
        Field("price", "cost", Role.MONEY),
        Field("released", "date", Role.DATE),
        Field("weight", "mass", Role.NUMBER),
        Field("notes", None, Role.TEXT),
    )
)

LEFT = {
    "name": "Zorblat Kettle KX-4501 1.5 l",
    "maker": "Zorblat",
    "model": "KX-4501",
    "price": "$40.00",
    "released": "2021-03-01",
    "weight": "2",
}
RIGHT = {
    "title": "zorblat kettle kx4501, 1500ml",
    "brand": "ZORBLAT",
    "mpn": "kx4501",
    "cost": "50",
    "date": "2020",
    "mass": "1",
}


def compare(
    left: Mapping[str, str], right: Mapping[str, str], schema: Schema = PRODUCTS
) -> dict[str, float]:
    a, b = Row("a", left), Row("b", right)
    fillers = [Row(str(i), {"title": f"unrelated item {i}"}) for i in range(20)]
    comparer = Comparer(schema, [a], [b, *fillers])
    row = comparer.evidence([(comparer.left(a), comparer.right(b))])
    assert row.dtype == np.float32
    return dict(zip(comparer.names, row[0].tolist(), strict=True))


def test_a_vector_has_one_number_per_name_in_a_fixed_order() -> None:
    names = evidence_names(PRODUCTS)
    assert list(compare(LEFT, RIGHT)) == list(names)
    assert len(set(names) | set(RIVALRY)) == len(names) + len(RIVALRY)
    assert names[: len(GENERAL)] == GENERAL


def test_general_evidence_has_the_same_names_on_any_schema() -> None:
    other = Schema((Field("a", "b", Role.TITLE),))
    assert evidence_names(other) == GENERAL


def test_a_lone_column_is_not_described_twice_but_several_of_one_role_are() -> None:
    assert not [n for n in evidence_names(PRODUCTS) if n.startswith("[price]")]
    several = Schema(
        (
            Field("name", "name", Role.TITLE),
            Field("list", "list", Role.MONEY),
            Field("sale", "sale", Role.MONEY),
            Field("born", "born", Role.DATE),
            Field("died", "died", Role.DATE),
        )
    )
    found = compare(
        {"name": "x", "list": "10", "sale": "8", "born": "1900", "died": "1950"},
        {"name": "x", "list": "10", "sale": "4", "born": "1901", "died": ""},
        several,
    )
    assert found["[list] relative gap"] == 0
    assert found["[sale] relative gap"] == 0.5
    assert found["[born] years apart"] == 1
    assert math.isnan(found["[died] years apart"])
    assert found["money: relative gap"] == 0, "the closest column speaks for the role"


def test_agreement_is_found_through_spelling_case_and_units() -> None:
    found = compare(LEFT, RIGHT)
    assert found["codes: left ones found on the right"] == 1
    assert found["codes: left ones missing on the right"] == 0
    assert found["codes: closest spelling"] == 1
    assert found["quantities: agreeing"] == 1
    assert found["quantities: conflicting"] == 0
    assert found["[maker] same spelling"] == 100
    assert found["code: best field"] == pytest.approx(100 * 12 / 13)
    assert found["money: relative gap"] == pytest.approx(0.2)
    assert found["number: relative gap"] == 0.5
    assert found["date: years apart"] == 1
    assert found["title: same first word"] == 1


def test_disagreement_is_counted_on_each_side() -> None:
    found = compare(
        {"name": "Zorblat kettle AB1234 2 l steel"},
        {"title": "Zorblat kettle CD9876 3 l"},
    )
    assert found["codes: left ones missing on the right"] == 1
    assert found["codes: right ones missing on the left"] == 1
    assert found["quantities: conflicting"] == 1
    assert (
        found["numbers: only on the left"] == found["numbers: only on the right"] == 2
    )
    assert (
        found["title: words only on the left"] > found["title: words only on the right"]
    )
    assert found["title: strongest word missing on the right"] > 0


def test_nothing_to_compare_is_nan_and_never_zero() -> None:
    found = compare({"name": "kettle"}, {"title": ""})
    for name in (
        "record: shared words",
        "title: weight shared",
        "title: left explained allowing typos",
        "title: same spelling",
        "numbers: overlap",
        "codes: shared",
        "quantities: agreeing",
        "money: relative gap",
        "text: best field",
        "code: best field",
        "[maker] same spelling",
    ):
        assert math.isnan(found[name]), name
    assert found["[maker] blank sides"] == 3
    assert compare(LEFT, {**RIGHT, "brand": ""})["[maker] blank sides"] == 2


def test_punctuation_alone_is_no_title() -> None:
    found = compare({"name": "?"}, {"title": "!"})
    assert math.isnan(found["title: overlap both ways"])
    assert found["title: same spelling"] == 0


def test_a_rare_shared_word_counts_for_more_than_a_common_one() -> None:
    schema = Schema((Field("name", "name", Role.TITLE),))
    rows = [Row(str(i), {"name": f"trading {i}"}) for i in range(50)]
    rows += [Row("x", {"name": "trading quibble"}), Row("y", {"name": "trading 7"})]
    comparer = Comparer(schema, rows, rows)
    last, other = comparer.left(rows[-2]), comparer.right(rows[-1])
    found = dict(
        zip(comparer.names, comparer.evidence([(last, other)])[0], strict=True)
    )
    assert (
        found["title: strongest word missing on the right"]
        > found["title: weight shared"]
    )


def test_words_joined_on_one_side_are_not_missing() -> None:
    found = compare(
        {"name": "zorblat steam cleaner"}, {"title": "zorblat steamcleaner"}
    )
    assert found["title: words only on the left"] == 0


def test_a_column_only_one_list_has_still_adds_words_to_the_record() -> None:
    without = compare({"name": "kettle"}, {"title": "kettle", "brand": "zorblat"})
    noted = compare(
        {"name": "kettle", "notes": "zorblat"}, {"title": "kettle", "brand": "zorblat"}
    )
    assert noted["record: shared words"] > without["record: shared words"]


def test_a_very_long_cell_is_judged_on_its_start() -> None:
    long = compare({"name": "kettle " * 100_000}, {"title": "kettle"})
    assert long["title: left length"] == 2000


@given(st.dictionaries(st.sampled_from(sorted(LEFT)), st.text(max_size=40)))
def test_any_text_gives_a_whole_vector(fields: dict[str, str]) -> None:
    found = compare(fields, RIGHT)
    assert not any(math.isinf(v) for v in found.values())


def test_no_pairs_is_an_empty_matrix() -> None:
    comparer = Comparer(PRODUCTS, [], [])
    assert comparer.evidence([]).shape == (0, len(comparer.names))


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("1,299.00", 1299),
        ("$ 12,99", 12.99),
        ("1.299,50 EUR", 1299.5),
        ("USD 7", 7),
        ("-3", -3),
    ],
)
def test_numbers_are_read_in_either_notation(text: str, value: float) -> None:
    assert number(text) == value


@pytest.mark.parametrize("text", ["", "about ten", "10-20", "inf", "nan"])
def test_what_is_not_a_number_is_nan(text: str) -> None:
    assert math.isnan(number(text))


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("2020-02-29", (2020, 2, 29)),
        ("31/12/1999", (1999, 12, 31)),
        ("12/31/1999", (1999, 12, 31)),
        ("05/05/2001", (2001, 5, 5)),
        ("03/04/2001", (2001, None, None)),
        ("1997.0", (1997, None, None)),
        ("2020-02-31", None),
        ("soon", None),
    ],
)
def test_a_date_is_only_as_exact_as_the_text(text: str, value: object) -> None:
    assert day(text) == value


def test_full_dates_are_compared_to_the_day() -> None:
    found = compare({**LEFT, "released": "2020-01-01"}, {**RIGHT, "date": "2020-07-01"})
    assert found["date: years later on the left"] == pytest.approx(-0.498, abs=0.001)


def test_a_negative_amount_has_a_gap_but_no_ratio() -> None:
    found = compare({**LEFT, "price": "-40"}, RIGHT)
    assert found["money: relative gap"] == pytest.approx(1.8)
    assert math.isnan(found["money: ratio, log"])


def test_codes_are_told_from_words_and_short_numbers() -> None:
    assert codes("kx-4501 2020 a1b2 12345 kettle 7up") == {"kx4501", "a1b2", "12345"}


def test_units_of_one_dimension_are_one_scale() -> None:
    assert quantities("1 tb") == quantities("1000gb")
    assert quantities("5 metres, 3 gbx") == {}


def test_accents_go_and_other_scripts_stay() -> None:
    assert normalise("Crème BRÛLÉE") == "creme brulee"
    assert normalise("Чай №1") == "чаи no1"


def test_a_schema_needs_a_title_both_lists_have() -> None:
    with pytest.raises(ValueError, match="title"):
        Schema((Field("name", None, Role.TITLE),))
    with pytest.raises(ValueError, match="one name"):
        Schema((Field("name", "title", Role.TITLE),), one_list=True)


class TestRivals:
    record = np.array([0, 0, 0, 1, 2, 2])
    value = np.array([0.9, 0.5, 0.7, 0.4, 0.6, np.nan], dtype=np.float32)

    def leads(self, batches: int) -> np.ndarray:
        ranked = np.repeat(self.value[:, None], len(RANKED), axis=1)
        rivals = Rivals(3)
        for part in np.array_split(np.arange(6), batches):
            rivals.add(self.record[part], ranked[part])
        found = rivals.evidence(self.record, ranked)
        assert found.shape == (6, len(RANKED))
        return found[:, 0]

    @pytest.mark.parametrize("batches", [1, 2, 6])
    def test_a_pair_is_measured_against_the_best_other_candidate(
        self, batches: int
    ) -> None:
        lead = self.leads(batches)
        np.testing.assert_allclose(lead[:3], [0.2, -0.4, -0.2], atol=1e-6)

    def test_with_no_comparable_rival_the_lead_is_over_nothing(self) -> None:
        np.testing.assert_allclose(self.leads(1)[3:], [0.4, 0.6, np.nan], atol=1e-6)


class TestConfirmed:
    pairs = (("a", "x"), ("a", "y"), ("b", "x"), ("c", "z"))

    def test_only_other_links_of_a_record_count(self) -> None:
        links = Confirmed([("a", "x"), ("a", "x"), ("q", "z")])
        assert links.evidence(self.pairs).tolist() == [[0, 0], [1, 0], [0, 1], [0, 1]]

    def test_in_one_list_a_link_counts_whichever_record_comes_first(self) -> None:
        links = Confirmed([("b", "a"), ("a", "b"), ("c", "a")], one_list=True)
        found = links.evidence([("a", "b"), ("b", "a"), ("b", "c"), ("d", "a")])
        assert found.tolist() == [[1, 0], [0, 1], [1, 1], [0, 2]]

    def test_no_confirmed_links_is_unknown_and_not_none(self) -> None:
        assert np.isnan(Confirmed([]).evidence(self.pairs)).all()

    def test_no_pairs_is_an_empty_matrix(self) -> None:
        assert Confirmed([("a", "x")]).evidence([]).shape == (0, 2)


def rows(**columns: list[str]) -> list[Row]:
    size = len(next(iter(columns.values())))
    return [Row(str(i), {k: v[i] for k, v in columns.items()}) for i in range(size)]


WORDS = ["amber", "birch", "cedar", "dune", "ember", "fjord", "grove", "haze"]
NAMES = [f"{a} {b} trading" for a in WORDS for b in WORDS[:3]]


def roles(schema: Schema) -> dict[tuple[str | None, str | None], Role]:
    return {(f.left, f.right): f.role for f in schema.fields}


def test_columns_named_differently_are_paired_by_header_kind_and_content() -> None:
    n = len(NAMES)
    left = rows(
        company=NAMES,
        town=[WORDS[i % 5] + "ville" for i in range(n)],
        phone=["+000 000 000 000"] * n,
        balance=[f"{i}.50" for i in range(n)],
        opened=[f"2020-01-{i + 1:02}" for i in range(n)],
        staff=[str(i) for i in range(n)],
        empty=[""] * n,
    )
    right = rows(
        merchant_name=NAMES[::-1],
        city=[WORDS[i % 4] + "ville" for i in range(n)],
        contact=["+000 000 000 000"] * n,
        c1=[f"{i}.75" for i in range(n)],
        since=[f"{i + 1:02}/01/2020" for i in range(n)],
        colour=[f"shade {i}" for i in range(n)],
    )
    assert roles(infer_schema(left, right)) == {
        ("company", "merchant_name"): Role.TITLE,
        ("town", "city"): Role.TEXT,
        ("phone", "contact"): Role.CODE,
        ("balance", "c1"): Role.MONEY,
        ("opened", "since"): Role.DATE,
        ("staff", None): Role.NUMBER,
        ("empty", None): Role.TEXT,
        (None, "colour"): Role.TEXT,
    }


@pytest.mark.parametrize(
    ("header", "values", "role"),
    [
        ("sku", ["KX-1", "KX-2", "plain"], Role.CODE),
        ("x", ["KX-1", "KX-2", "KX-3"], Role.CODE),
        ("x", ["a@example.invalid", "b@example.invalid"], Role.CODE),
        ("x", ["12345678", "87654321"], Role.CODE),
        ("x", ["1,234,567.50", "2,345,678.25"], Role.NUMBER),
        ("x", ["$5", "6", "7"], Role.MONEY),
        ("id", ["1", "2"], Role.CODE),
        ("x", ["$5", "$6"], Role.MONEY),
        ("price", ["1999", "2001"], Role.MONEY),
        ("x", ["1999", "2001"], Role.DATE),
        ("x", ["1.5", "22"], Role.NUMBER),
        ("x", ["blue", "green"], Role.TEXT),
    ],
)
def test_a_role_follows_from_the_values_and_the_header(
    header: str, values: list[str], role: Role
) -> None:
    table = rows(name=NAMES[: len(values)], **{header: values})
    assert roles(infer_schema(table, table))[header, header] is role


def test_a_persons_name_may_be_split_over_columns() -> None:
    table = rows(first_name=WORDS, last_name=WORDS[::-1], city=WORDS)
    assert roles(infer_schema(table, table)) == {
        ("first_name", "first_name"): Role.TITLE,
        ("last_name", "last_name"): Role.TITLE,
        ("city", "city"): Role.TEXT,
    }


def test_without_a_telling_header_the_most_distinct_words_are_the_title() -> None:
    table = rows(a=["x y"] * len(NAMES), b=NAMES)
    assert roles(infer_schema(table, table))["b", "b"] is Role.TITLE


def test_lists_of_codes_alone_can_still_be_linked() -> None:
    table = rows(code=["KX-1", "KX-2", "KX-3"])
    assert roles(infer_schema(table, table)) == {("code", "code"): Role.TITLE}


def test_lists_with_nothing_in_common_are_refused() -> None:
    with pytest.raises(ValueError, match="title"):
        infer_schema(rows(a=["1", "2"]), rows(b=["blue", "green"]))
