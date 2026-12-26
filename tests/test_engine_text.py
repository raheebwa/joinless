# SPDX-License-Identifier: MIT
"""How the engine reads raw values: missing values, numbers, dates, model numbers."""

from __future__ import annotations

import math
from datetime import date

import pytest

from joinless.engine.text import (
    extract_codes,
    extract_numbers,
    is_missing,
    looks_numeric,
    normalize,
    parse_date,
    parse_number,
    quantities_agree,
    quantities_by_unit,
)


@pytest.mark.parametrize("value", [None, "", "   ", "NaN", "null", "N/A", float("nan")])
def test_blank_and_placeholder_values_count_as_missing(value: object) -> None:
    assert is_missing(value)


@pytest.mark.parametrize("value", ["0", 0, "none of these", "x"])
def test_real_values_are_not_missing(value: object) -> None:
    assert not is_missing(value)


def test_normalising_folds_case_accents_and_punctuation() -> None:
    assert normalize("  Café-Noir,  DSC/W120 ") == "cafe noir dsc w120"


def test_normalising_keeps_decimal_points_inside_numbers() -> None:
    assert normalize("Version 2.0 (beta).") == "version 2.0 beta"


def test_a_hyphenated_model_number_is_found_whole_and_by_its_coded_part() -> None:
    codes = extract_codes("Sony DSC-W120 digital camera")
    assert "dscw120" in codes
    assert "w120" in codes
    assert "sony" not in codes


def test_a_model_number_split_by_a_space_still_meets_its_joined_form() -> None:
    assert extract_codes("DSC W120") & extract_codes("dsc-w120")


def test_a_long_pure_digit_token_is_a_model_number_but_a_short_one_is_not() -> None:
    codes = extract_codes("XPS 13 9310 laptop")
    assert "9310" in codes
    assert "13" not in codes


def test_a_version_string_is_a_code() -> None:
    assert "v20" in extract_codes("driver v2.0")


def test_capacities_are_numbers_not_codes_and_agree_across_units() -> None:
    assert "500gb" not in extract_codes("500GB drive")
    assert extract_numbers("1TB drive") == extract_numbers("1000 GB drive")
    assert extract_numbers("2.0 GHz") == extract_numbers("2000mhz")


def test_bare_numbers_are_kept_without_trailing_zeros() -> None:
    assert extract_numbers("model 13.30 and 7") == frozenset({"13.3", "7"})


def test_a_short_letter_suffix_written_apart_meets_the_joined_model_number() -> None:
    assert extract_codes("Varokin QX1100 IS camera") == extract_codes(
        "Varokin QX1100IS blue"
    )


def test_a_preposition_after_a_model_number_is_not_its_suffix() -> None:
    assert extract_codes("Varokin QX1100 or QX1200") == frozenset({"qx1100", "qx1200"})


def test_model_numbers_differing_only_in_their_suffix_still_differ() -> None:
    assert extract_codes("QX1100B") != extract_codes("QX1100C")


def test_a_longer_word_after_a_model_number_is_not_its_suffix() -> None:
    assert extract_codes("QX1100 camera") == frozenset({"qx1100"})


def test_a_resolution_mark_is_not_stripped_to_a_bare_number() -> None:
    assert extract_codes("1080p screen") == frozenset({"1080p"})


def test_a_number_is_not_read_with_the_digits_of_the_next_quantity() -> None:
    assert extract_numbers("149.00 46in") == frozenset({"149", "46in"})


def test_a_price_after_a_short_word_is_not_read_as_a_model_number() -> None:
    assert extract_codes("Varokin camera blue 199.99") == frozenset()


def test_quantities_are_grouped_by_unit_and_bare_numbers_left_out() -> None:
    numbers = extract_numbers("player 8GB 2.0 GHz 149.00 46in")
    assert quantities_by_unit(numbers) == {
        "gb": frozenset({"8gb"}),
        "ghz": frozenset({"2ghz"}),
        "in": frozenset({"46in"}),
    }


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("10.1 megapixels", "10 megapixel"),
        ("12.3MP", "12MP"),
        ("9.1MP", "9MP"),
        ("9.9MP", "10MP"),
        ("46in", "46 inch"),
        ("1.5kg", "1500g"),
        ("8GB 2GB", "2GB"),
    ],
)
def test_quantities_agree_when_one_is_the_other_stated_less_precisely(
    left: str, right: str
) -> None:
    x = quantities_by_unit(extract_numbers(left))
    y = quantities_by_unit(extract_numbers(right))
    (unit,) = x.keys() & y.keys()
    assert quantities_agree(x[unit], y[unit])
    assert quantities_agree(y[unit], x[unit])


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("8GB", "16GB"),
        ("46in", "52 inch"),
        ("2.7in", "2.5in"),
        ("10.1MP", "11MP"),
        ("2.0 GHz", "2.2 GHz"),
    ],
)
def test_quantities_that_differ_beyond_their_precision_do_not_agree(
    left: str, right: str
) -> None:
    x = quantities_by_unit(extract_numbers(left))
    y = quantities_by_unit(extract_numbers(right))
    (unit,) = x.keys() & y.keys()
    assert not quantities_agree(x[unit], y[unit])


def test_quantities_in_exponent_form_agree_only_when_equal() -> None:
    huge = frozenset({"1e+06x"})
    assert quantities_agree(huge, huge)
    assert not quantities_agree(huge, frozenset({"1x"}))


def test_spelled_out_units_read_as_their_short_forms() -> None:
    assert extract_numbers("52 inch") == extract_numbers("52in")
    assert extract_numbers("52 inches") == extract_numbers("52in")
    assert extract_numbers("7.2 Megapixel") == extract_numbers("7.2MP")


def test_extracting_from_text_without_codes_gives_empty_sets() -> None:
    assert extract_codes("plain words only") == frozenset()
    assert extract_numbers("plain words only") == frozenset()


@pytest.mark.parametrize(
    ("value", "expected"),
    [(12, 12.0), (3.5, 3.5), ("$1,299.99", 1299.99), (" -4 ", -4.0), ("EUR 7", 7.0)],
)
def test_numbers_are_read_through_currency_and_thousands_marks(
    value: object, expected: float
) -> None:
    assert parse_number(value) == pytest.approx(expected)


def test_numbers_in_scientific_notation_are_read() -> None:
    assert parse_number("3.19E1") == pytest.approx(31.9)
    assert looks_numeric("1.2290004E3")


def test_a_decimal_comma_is_read_as_a_decimal_point() -> None:
    assert parse_number("€ 104,30") == pytest.approx(104.3)
    assert parse_number("1.234,50") == pytest.approx(1234.5)
    assert parse_number("1,234") == pytest.approx(1234.0)


@pytest.mark.parametrize("value", ["about", None, True, "1.2.3.4", ""])
def test_unreadable_numbers_are_none(value: object) -> None:
    assert parse_number(value) is None


@pytest.mark.parametrize(
    "value",
    [
        "2021-03-04",
        "03/04/2021",
        "4 March 2021",
        "March 4, 2021",
        "4 Mar 2021",
        date(2021, 3, 4),
    ],
)
def test_common_date_spellings_read_as_the_same_day(value: object) -> None:
    assert parse_date(value) == date(2021, 3, 4).toordinal()


def test_a_datetime_string_reads_as_its_day() -> None:
    assert parse_date("2021-03-04T10:00:00") == date(2021, 3, 4).toordinal()


@pytest.mark.parametrize("value", ["soon", None, 2021, "32/13/2021"])
def test_unreadable_dates_are_none(value: object) -> None:
    assert parse_date(value) is None


def test_nan_is_not_a_number_value() -> None:
    assert parse_number(math.nan) is None


@pytest.mark.parametrize("value", ["$10.00", "12 USD", "-3", "1,299", 7, 2.5])
def test_values_that_are_a_number_apart_from_a_mark_look_numeric(value: object) -> None:
    assert looks_numeric(value)


@pytest.mark.parametrize("value", ["Model 500", "abc", "12 34", None])
def test_values_with_words_around_a_number_do_not_look_numeric(value: object) -> None:
    assert not looks_numeric(value)
