# SPDX-License-Identifier: MIT
"""Names written differently must read alike, and different names must not."""

from __future__ import annotations

import pytest

from joinless.engine.sanctions import Kind
from joinless.engine.sanctions.names import (
    is_common,
    is_stock_company,
    likeness,
    tokens,
)

PERSON, COMPANY, SHIP = Kind.PERSON, Kind.ORGANISATION, Kind.VESSEL


def texts(name: str, kind: Kind) -> list[str]:
    return sorted(token.text for token in tokens(name, kind))


@pytest.mark.parametrize(
    ("left", "right", "kind"),
    [
        ("Orvel Tanzimov", "TANZIMOV, Orvel", PERSON),
        ("Орвел Танзимов", "Orvel Tanzimov", PERSON),
        ("Ю́рий Щукельев", "Iurii Shchukelyev", PERSON),
        ("Orvel Šugarjov", "Orvel Shugarjov", PERSON),
        ("Orvel Tanzimovitj", "Orvel Tanzimovich", PERSON),
        ("Abd al-Rahman Zelqa", "ABDULRAHMAN ZELQA", PERSON),
        ("عبد الرحمن زلقا", "عبدالرحمن زلقا", PERSON),
        ("Dr. Orvel van der Zelqa", "Orvel Zelqa", PERSON),
        ("Orvel bin Zelqa al-Quillon", "Orvel Zelqa Quillon", PERSON),
        ("甲 乙", "甲乙", PERSON),
        ("Veltro Zinc Ltd.", "VELTRO ZINC G.m.b.H.", COMPANY),
        ("ООО «Велтро-Цинк»", "Veltro Tsink Limited Liability Company", COMPANY),
        (
            "Obshchestvo s ogranichennoy otvetstvennostyu Veltro",
            "Veltro S.A.R.L.",
            COMPANY,
        ),
        ("Veltrovskij zavod", "Veltrovsk Plant", COMPANY),
        ("NPO Veltro", "Scientific Production Association Veltro", COMPANY),
        ("M/V Quillon Star", "QUILLON STAR", SHIP),
    ],
)
def test_two_spellings_of_one_name_have_the_same_words(
    left: str, right: str, kind: Kind
) -> None:
    assert texts(left, kind) == texts(right, kind)


@pytest.mark.parametrize(
    ("name", "kind", "size"),
    [
        ("Du Zelq", PERSON, 2),
        ("al-Zelqa", PERSON, 1),
        ("Zelqa Abd", PERSON, 2),
        ("The Company Ltd", COMPANY, 3),
        ("!!!", COMPANY, 0),
    ],
)
def test_words_that_are_sometimes_noise_stay_when_little_else_does(
    name: str, kind: Kind, size: int
) -> None:
    assert len(tokens(name, kind)) == size


def alike(left: str, right: str, kind: Kind = PERSON) -> float:
    (one,), (other,) = tokens(left, kind), tokens(right, kind)
    return likeness(one, other)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Tanzimov", "Tanzimof"),
        ("Tanzimov", "Tanzmiov"),
        ("Zulqafar", "Zolqefar"),
        ("Aleksandr", "Oleksandr"),
        ("قلزمان", "Qalzman"),
    ],
)
def test_small_spelling_differences_still_read_as_one_word(
    left: str, right: str
) -> None:
    assert 0.75 <= alike(left, right) < 1


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Tanzimov", "Quillon"),
        ("Unit26", "Unit27"),
        ("Zun", "Zan"),
        ("Abdulmalik", "Abdulkhaliq"),
        ("Orvel", "X"),
        ("Zulo", "Zeli"),
    ],
)
def test_different_words_do_not_read_as_one(left: str, right: str) -> None:
    assert alike(left, right) < 0.75


def test_an_initial_stands_for_a_name_that_starts_with_it() -> None:
    assert alike("O", "Orvel") == 0.8


def test_common_names_are_known_and_short_chinese_names_count_as_common() -> None:
    assert [
        is_common(tokens(name, PERSON)[0]) for name in ("Smith", "甲乙", "Tanzimov")
    ] == [
        True,
        True,
        False,
    ]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Veltro JSC", True),
        ("Акционерное общество Велтро", True),
        ("Veltro Ltd", False),
        ("Obshchestvo s ogranichennoy otvetstvennostyu Veltro", False),
        ("Veltro", None),
    ],
)
def test_the_legal_form_says_whether_a_company_issues_shares(
    name: str, expected: bool | None
) -> None:
    assert is_stock_company(name) is expected
