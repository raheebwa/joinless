# SPDX-License-Identifier: MIT
"""Nothing that could be a hit may vanish without a word, and no request may cost too much."""

from __future__ import annotations

import time
import tracemalloc

import pytest

from joinless.engine.sanctions import (
    Birth,
    Hit,
    Kind,
    ListedName,
    ListedParty,
    Party,
    Screener,
    Unscreenable,
    unread,
)
from joinless.engine.types import Decision

MATCH, UNSURE, NO_MATCH = Decision.MATCH, Decision.UNSURE, Decision.NO_MATCH


def entry(
    name: str,
    kind: Kind = Kind.PERSON,
    birth: Birth | None = None,
    countries: tuple[str, ...] = (),
    number: str = "",
) -> ListedParty:
    return ListedParty(
        "TEST",
        name,
        kind,
        (ListedName(name),),
        (birth,) if birth else (),
        countries,
        (number,) if number else (),
    )


def screened(listed: ListedParty, party: Party) -> Hit:
    (hit,) = Screener([listed]).screen(party)
    return hit


def test_an_exact_name_with_another_birth_is_shown_with_its_reason() -> None:
    hit = screened(
        entry("Kim Chol", birth=Birth(1950, 1950), countries=("KP",)),
        Party("Kim Chol", birth="1970", countries=("BR",), kind=Kind.PERSON),
    )
    assert hit.decision is NO_MATCH
    assert "birth differs: given 1970, listed 1950" in hit.evidence


def test_two_names_and_the_same_birth_date_are_shown_however_long_the_names() -> None:
    hit = screened(
        entry("Orvel Zelqa Tarn Quimby Osk Belzin", birth=Birth(1963, 1963, 8, 20)),
        Party(
            "Orvel Mirabel Hopfen Druvik Zelqa Strand Plonk",
            birth="1963-08-20",
            countries=("BR",),
            kind=Kind.PERSON,
        ),
    )
    assert hit.decision is UNSURE
    assert any(line.startswith("date of birth agrees") for line in hit.evidence)


def test_a_listed_name_of_one_word_is_shown_with_its_birth_date() -> None:
    hit = screened(
        entry("Mohammed", birth=Birth(1963, 1963, 8, 20), countries=("IQ",)),
        Party("Mohammed", birth="1963-08-20", countries=("BR",), kind=Kind.PERSON),
    )
    assert hit.decision is not NO_MATCH


def test_one_name_and_the_same_birth_date_are_not_enough() -> None:
    screener = Screener([entry("Orvel Tarn Quimby", birth=Birth(1963, 1963, 8, 20))])
    party = Party("Orvel Hopfen Strand", birth="1963-08-20", kind=Kind.PERSON)
    assert screener.screen(party) == []


def test_an_exact_name_survives_a_crowd_of_the_same_name() -> None:
    crowd = [
        ListedParty("TEST", str(n), Kind.PERSON, (ListedName("Orvel Zelqa"),))
        for n in range(60)
    ]
    hits = Screener(crowd).screen(Party("Zelqa, Orvel", kind=Kind.PERSON))
    assert len(hits) == 60


def test_an_exact_name_listed_as_another_kind_goes_to_a_reviewer() -> None:
    hit = screened(
        entry("Orvel Quill Zelqa", Kind.ORGANISATION),
        Party("Orvel Quill Zelqa", kind=Kind.PERSON),
    )
    assert hit.decision is UNSURE
    assert "held for review: listed as organisation, asked as person" in hit.evidence


@pytest.mark.parametrize("name", ["", "   ", "???", "...", "1234", "\u02bc\u02bc"])
def test_a_name_without_letters_is_refused(name: str) -> None:
    screener = Screener([entry("Orvel Zelqa")])
    with pytest.raises(Unscreenable, match="no letters"):
        screener.screen(Party(name))
    with pytest.raises(Unscreenable, match="no letters"):
        screener.screen(Party("Orvel Zelqa", aliases=(name,)))


@pytest.mark.parametrize(
    ("name", "script"),
    [
        ("Ορβελ Ζελκα", "Greek"),
        ("אורבל זלקה", "Hebrew"),
        ("周小平", "Chinese"),
        ("ორველ", "Georgian"),
        ("Orvel Ζελκα", "Greek"),
    ],
)
def test_a_script_that_cannot_be_read_is_reported(name: str, script: str) -> None:
    (line,) = unread(Party(name))
    assert line == (
        f"{script} letters cannot be put into Latin ones, so they were compared only "
        f"with names listed in {script}"
    )
    assert line in screened(entry(name), Party(name, kind=Kind.PERSON)).evidence


@pytest.mark.parametrize(
    "name", ["Orvel Zelqa", "Орвел Зелька", "قلزمان", "Ørvel Żelqa №", "Ħorvel"]
)
def test_a_script_that_can_be_read_needs_no_warning(name: str) -> None:
    assert unread(Party(name, birth="1963", countries=("RU",))) == []


def test_facts_that_could_not_be_used_are_reported_without_a_hit() -> None:
    party = Party("Orvel", birth="?", countries=("Atlantis",), identifiers=("12", "-"))
    assert unread(party) == [
        'birth "?" was not understood, so it was not compared',
        'country "Atlantis" was not recognised, so it was not compared',
        'identifier "12" is too short to look up',
        'identifier "-" is too short to look up',
    ]


def test_a_number_and_a_common_word_are_not_a_match_and_the_conflict_is_shown() -> None:
    hit = screened(
        entry(
            "Mohammed Tarvok Belzin",
            Kind.PERSON,
            Birth(1970, 1970),
            ("IQ",),
            "12345678",
        ),
        Party("Mohammed Ali Hassan", (), "1999", ("BR",), ("12345678",), Kind.PERSON),
    )
    assert (hit.decision, hit.score) == (UNSURE, 0.6)
    assert hit.evidence[0] == "the same identifier is listed: 12345678"
    assert "birth differs: given 1999, listed 1970" in hit.evidence
    assert "country differs: given BR, listed Iraq" in hit.evidence
    assert "held for review: the names share only common words" in hit.evidence


@pytest.mark.parametrize("name", ["Bank Quimbly", "Quimbly Trading Company"])
def test_a_number_and_a_trade_word_are_not_a_match(name: str) -> None:
    hit = screened(
        entry("Veltro Bank Trading", Kind.ORGANISATION, number="12345678"),
        Party(name, identifiers=("12345678",), kind=Kind.ORGANISATION),
    )
    assert hit.decision is UNSURE


@pytest.mark.parametrize(
    ("birth", "country"), [("1999", ""), ("", "BR"), ("1999", "BR")]
)
def test_a_number_and_a_rare_name_are_held_when_a_fact_differs(
    birth: str, country: str
) -> None:
    hit = screened(
        entry("Orvel Tarn Zelqa", Kind.PERSON, Birth(1970, 1970), ("IQ",), "12345678"),
        Party("Mirabel Zelqa", (), birth, (country,) if country else (), ("12345678",)),
    )
    assert hit.decision is UNSURE
    assert "held for review: the number agrees but other facts differ" in hit.evidence


def test_a_number_with_the_whole_name_or_the_birth_is_a_match_though_common() -> None:
    smith = entry("John Smith", Kind.PERSON, Birth(1970, 1970), number="12345678")
    whole = Party("Smith John", identifiers=("12345678",), kind=Kind.PERSON)
    assert screened(smith, whole).decision is MATCH
    born = Party("John Hopfen", birth="1970", identifiers=("12345678",))
    assert screened(smith, born).decision is MATCH


def test_a_number_never_weakens_a_match_by_name() -> None:
    zelqa = entry(
        "Orvel Tarn Zelqa", Kind.PERSON, Birth(1970, 1970, 3, 4), ("IQ",), "12345678"
    )
    party = Party(
        "Orvel Tarn Zelqa", (), "1970-03-04", ("BR",), ("12345678",), Kind.PERSON
    )
    hit = screened(zelqa, party)
    assert (hit.decision, hit.score) == (MATCH, 0.99)
    assert "country differs: given BR, listed Iraq" in hit.evidence


def test_a_passport_number_equal_to_a_ship_number_is_not_that_ship() -> None:
    hit = screened(
        entry("Quillon Star", Kind.VESSEL, number="1234567"),
        Party("Orvel Zelqa", identifiers=("1234567",), kind=Kind.PERSON),
    )
    assert hit.decision is UNSURE
    assert "held for review: listed as vessel, asked as person" in hit.evidence


def test_a_different_legal_form_is_said() -> None:
    hit = screened(
        entry("Veltro Zinc LLC", Kind.ORGANISATION),
        Party("Veltro Zinc JSC", kind=Kind.ORGANISATION),
    )
    assert "the legal form differs: only one of the two issues shares" in hit.evidence


@pytest.mark.parametrize(
    ("party", "reason"),
    [
        (Party("a" * 30_000), "a name may hold at most 500 characters"),
        (
            Party("Orvel", aliases=("b" * 501,)),
            "a name may hold at most 500 characters",
        ),
        (Party("a" * 101), "a word of a name may hold at most 100 letters"),
        (Party("ß" * 60), "a word of a name may hold at most 100 letters"),
        (Party("a " * 61), "a name may hold at most 60 words"),
        (Party("Orvel", aliases=("a " * 60,) * 10), "at most 600 words in all"),
        (Party("Orvel", aliases=("Zelqa",) * 51), "at most 50 aliases"),
        (Party("Orvel", identifiers=("1" * 6,) * 51), "at most 50 identifiers"),
        (Party("Orvel", countries=("RU",) * 51), "at most 50 countries"),
        (
            Party("Orvel", identifiers=("1" * 501,)),
            "an identifier may hold at most 500",
        ),
        (Party("Orvel", countries=("x" * 501,)), "a country may hold at most 500"),
        (Party("Orvel", birth="1" * 501), "a birth may hold at most 500"),
    ],
)
def test_a_party_too_large_to_screen_is_refused(party: Party, reason: str) -> None:
    with pytest.raises(Unscreenable, match=reason):
        Screener([entry("Orvel Zelqa")]).screen(party)


def test_the_largest_name_allowed_stays_cheap() -> None:
    screener = Screener([entry("Orvel Zelqa")])
    name = " ".join(chr(97 + n) * 100 for n in range(4))
    tracemalloc.start()
    started = time.perf_counter()
    screener.screen(Party(name))
    assert time.perf_counter() - started < 5
    assert tracemalloc.get_traced_memory()[1] < 20_000_000
    tracemalloc.stop()


def test_screening_many_parties_does_not_grow_the_index() -> None:
    screener = Screener([entry("Orvel Zelqa")])
    before = len(screener._weights)
    screener.screen(Party("Mirabel Hopfenstrand"))
    assert len(screener._weights) == before
