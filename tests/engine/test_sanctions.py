# SPDX-License-Identifier: MIT
"""Screening decisions: who is matched, who goes to a reviewer, and what is said about it."""

from __future__ import annotations

import pytest

from joinless.engine.sanctions import (
    Birth,
    Hit,
    Kind,
    ListedName,
    ListedParty,
    Party,
    Screener,
)
from joinless.engine.types import Decision

MATCH, UNSURE, NO_MATCH = Decision.MATCH, Decision.UNSURE, Decision.NO_MATCH


def listed(
    party_id: str,
    kind: Kind,
    *names: str,
    birth: Birth | None = None,
    countries: tuple[str, ...] = (),
    identifiers: tuple[str, ...] = (),
    weak: bool = False,
) -> ListedParty:
    spellings = [ListedName(name) for name in names]
    if weak:
        spellings[-1] = ListedName(names[-1], weak=True)
    births = (birth,) if birth else ()
    return ListedParty(
        "TEST", party_id, kind, tuple(spellings), births, countries, identifiers
    )


LISTED = [
    listed(
        "tanzimov",
        Kind.PERSON,
        "Orvel Bertovich Tanzimov",
        "Орвел Бертович Танзимов",
        "Old Miller",
        birth=Birth(1963, 1963, 8, 20),
        countries=("RU",),
        identifiers=("AB1234567",),
        weak=True,
    ),
    listed(
        "smith", Kind.PERSON, "John Smith", birth=Birth(1970, 1970), countries=("US",)
    ),
    listed("zelqa-1", Kind.PERSON, "Orvel Quill Zelqa", birth=Birth(1950, 1950)),
    listed("zelqa-2", Kind.PERSON, "Orvel Quill Zelqa", birth=Birth(1980, 1980)),
    listed("ping", Kind.PERSON, "Zhuq Xiao Ping", birth=Birth(1961, 1961, 2, 3)),
    listed(
        "veltro",
        Kind.ORGANISATION,
        "Veltro Zinc Limited Liability Company",
        countries=("CY",),
        identifiers=("9876543210",),
    ),
    listed(
        "ship", Kind.VESSEL, "Quillon Star", countries=("PA",), identifiers=("1234567",)
    ),
    listed("plane", Kind.UNKNOWN, "ZZ-ABC"),
]


@pytest.fixture(scope="module")
def screener() -> Screener:
    return Screener(LISTED)


def the_hit(hits: list[Hit], party_id: str) -> Hit:
    (hit,) = [hit for hit in hits if hit.listed.id == party_id]
    return hit


@pytest.mark.parametrize(
    "name",
    [
        "Orvel Bertovich Tanzimov",
        "TANZIMOV Orvel",
        "Tanzimov, O. Bertovich",
        "Орвел Танзимов",
        "Orvel Tanzimof",
    ],
)
def test_a_listed_person_is_matched_however_the_name_is_written(
    screener: Screener, name: str
) -> None:
    party = Party(name, birth="20/08/1963", countries=("Russia",), kind=Kind.PERSON)
    hit = the_hit(screener.screen(party), "tanzimov")
    assert hit.decision is MATCH
    assert hit.score > 0.7


def test_an_alias_of_the_customer_is_screened_too(screener: Screener) -> None:
    party = Party("Somebody Else", aliases=("Orvel Bertovich Tanzimov",), birth="1963")
    hit = the_hit(screener.screen(party), "tanzimov")
    assert hit.decision is MATCH
    assert "year of birth agrees: given 1963, listed 1963-08-20" in hit.evidence


def test_a_name_spaced_differently_is_still_found(screener: Screener) -> None:
    together = screener.screen(
        Party("Zhuq Xiaoping", birth="1961-02-03", kind=Kind.PERSON)
    )
    assert the_hit(together, "ping").decision is MATCH
    apart = Screener(
        [listed("one", Kind.PERSON, "Zhuq Xiaoping", birth=Birth(1961, 1961, 2, 3))]
    )
    hits = apart.screen(Party("Zhuq Xiao Ping", birth="1961-02-03", kind=Kind.PERSON))
    assert the_hit(hits, "one").decision is MATCH


def test_the_evidence_names_the_alias_the_gaps_and_what_agreed(
    screener: Screener,
) -> None:
    party = Party(
        "Орвел Танзимоф Junior", birth="1963-08-20", countries=("RU",), kind=Kind.PERSON
    )
    evidence = " | ".join(the_hit(screener.screen(party), "tanzimov").evidence)
    assert 'another name of "Orvel Bertovich Tanzimov"' in evidence
    assert '"tanzimof" read as a spelling of "tanzimov"' in evidence
    assert "in the name given but not in the listed one: junior" in evidence
    assert "in the listed name but not in the one given: bertovich" in evidence
    assert "date of birth agrees: given 1963-08-20, listed 1963-08-20" in evidence
    assert "country agrees: listed with Russia" in evidence


def test_a_common_name_alone_is_unsure(screener: Screener) -> None:
    hit = the_hit(screener.screen(Party("John Smith", kind=Kind.PERSON)), "smith")
    assert hit.decision is UNSURE
    assert (
        "held for review: this is a common name and nothing else confirms it"
        in hit.evidence
    )


def test_a_common_name_with_the_birth_date_is_a_match(screener: Screener) -> None:
    party = Party("John Smith", birth="1970", countries=("US",), kind=Kind.PERSON)
    assert the_hit(screener.screen(party), "smith").decision is MATCH


def test_two_names_without_a_birth_date_are_unsure(screener: Screener) -> None:
    party = Party("Zhuq Xiaoping", kind=Kind.PERSON)
    hit = the_hit(screener.screen(party), "ping")
    assert hit.decision is UNSURE


def test_a_different_birth_year_stops_a_match_and_says_so(screener: Screener) -> None:
    party = Party(
        "Orvel Bertovich Tanzimov", birth="1990", countries=("Iran",), kind=Kind.PERSON
    )
    hit = the_hit(screener.screen(party), "tanzimov")
    assert hit.decision is not MATCH
    assert "birth differs: given 1990, listed 1963-08-20" in hit.evidence
    assert "country differs: given Iran, listed Russia" in hit.evidence


@pytest.mark.parametrize("birth", ["1964", "1963-08-21", "1965-08-20"])
def test_a_near_miss_on_the_birth_date_is_not_a_match_on_two_names(
    screener: Screener, birth: str
) -> None:
    hit = the_hit(screener.screen(Party("Orvel Tanzimov", birth=birth)), "tanzimov")
    assert hit.decision is UNSURE
    assert any(line.startswith("birth is close but not equal") for line in hit.evidence)


def test_a_far_off_year_with_the_same_day_is_a_different_birth(
    screener: Screener,
) -> None:
    hits = screener.screen(Party("Orvel Bertovich Tanzimov", birth="1993-08-20"))
    assert any(
        line.startswith("birth differs") for line in the_hit(hits, "tanzimov").evidence
    )


def test_one_shared_name_and_a_birth_date_is_not_a_match(screener: Screener) -> None:
    party = Party(
        "Orvel Quimby", birth="1963-08-20", countries=("RU",), kind=Kind.PERSON
    )
    assert all(hit.decision is not MATCH for hit in screener.screen(party))


def test_people_who_share_a_whole_name_are_not_told_apart_without_a_birth_date(
    screener: Screener,
) -> None:
    hits = screener.screen(Party("Orvel Quill Zelqa", kind=Kind.PERSON))
    for party_id in ("zelqa-1", "zelqa-2"):
        hit = the_hit(hits, party_id)
        assert hit.decision is UNSURE
        assert "different listed people have this name" in hit.evidence[-1]
    dated = screener.screen(Party("Orvel Quill Zelqa", birth="1950", kind=Kind.PERSON))
    assert the_hit(dated, "zelqa-1").decision is MATCH


def test_three_rare_names_match_without_a_birth_date(screener: Screener) -> None:
    hits = screener.screen(Party("Orvel Bertovich Tanzimov", kind=Kind.PERSON))
    assert the_hit(hits, "tanzimov").decision is MATCH


def test_a_name_the_list_calls_weak_goes_to_a_reviewer() -> None:
    aka = listed("x", Kind.ORGANISATION, "Veltro Zinc", "Quimbly Tarn", weak=True)
    (hit,) = Screener([aka]).screen(Party("Quimbly Tarn", kind=Kind.ORGANISATION))
    assert hit.decision is UNSURE
    assert "the list itself marks that name as weak" in hit.evidence
    assert "held for review: only a name the list marks as weak agrees" in hit.evidence


def test_a_company_is_matched_across_legal_forms_and_scripts(
    screener: Screener,
) -> None:
    party = Party("ООО «Велтро Зинк»", countries=("Cyprus",), kind=Kind.ORGANISATION)
    assert the_hit(screener.screen(party), "veltro").decision is MATCH


def test_a_stock_company_is_not_the_limited_company_of_the_same_name(
    screener: Screener,
) -> None:
    party = Party("Veltro Zinc JSC", countries=("CY",), kind=Kind.ORGANISATION)
    assert the_hit(screener.screen(party), "veltro").decision is not MATCH


def test_a_ship_is_only_matched_by_its_number(screener: Screener) -> None:
    by_name = the_hit(
        screener.screen(Party("MV Quillon Star", kind=Kind.VESSEL)), "ship"
    )
    assert by_name.decision is UNSURE
    renamed = Party("Something New", identifiers=("IMO 1234567",), kind=Kind.VESSEL)
    assert the_hit(screener.screen(renamed), "ship").decision is MATCH


def test_an_identifier_settles_it_when_the_name_agrees(screener: Screener) -> None:
    party = Party("O. Tanzimov", identifiers=("ab 123-4567",), kind=Kind.PERSON)
    hit = the_hit(screener.screen(party), "tanzimov")
    assert (hit.decision, hit.score) == (MATCH, 0.99)
    assert hit.evidence[0] == "the same identifier is listed: ab 123-4567"


def test_an_identifier_with_an_unrelated_name_goes_to_a_reviewer(
    screener: Screener,
) -> None:
    hits = screener.screen(Party("Somebody Else", identifiers=("9876543210",)))
    hit = the_hit(hits, "veltro")
    assert hit.decision is UNSURE
    assert "but no listed name resembles the name given" in hit.evidence


def test_a_shared_number_and_surname_match_though_the_rest_differs() -> None:
    entry = listed(
        "x", Kind.PERSON, "Zhuq Bertil Osk Tarn Quimby", identifiers=("AB1234567",)
    )
    party = Party("Mirabel Quimby", identifiers=("AB1234567",), kind=Kind.PERSON)
    (hit,) = Screener([entry]).screen(party)
    assert hit.decision is MATCH


def test_a_shared_number_picks_one_of_two_namesakes() -> None:
    entries = [
        listed("a", Kind.PERSON, "Orvel Quill Zelqa", birth=Birth(1950, 1950)),
        listed(
            "b",
            Kind.PERSON,
            "Orvel Quill Zelqa",
            birth=Birth(1980, 1980),
            identifiers=("AB1234567",),
        ),
    ]
    party = Party("Orvel Quill Zelqa", identifiers=("AB1234567",), kind=Kind.PERSON)
    hits = Screener(entries).screen(party)
    assert [hit.decision for hit in hits] == [MATCH, UNSURE]
    assert hits[0].listed.id == "b"
    assert not any("held for review" in line for line in hits[0].evidence)


def test_a_party_of_unknown_kind_is_compared_with_every_kind(
    screener: Screener,
) -> None:
    found = {
        hit.listed.id
        for name in (
            "Orvel Bertovich Tanzimov",
            "Veltro Zinc",
            "Quillon Star",
            "ZZ ABC",
        )
        for hit in screener.screen(Party(name))
    }
    assert found >= {"tanzimov", "veltro", "ship", "plane"}


def test_a_party_on_no_list_gets_no_hits(screener: Screener) -> None:
    assert screener.screen(Party("Mirabel Hopfenstrand", birth="1977")) == []
    assert screener.screen(Party("...")) == []


def test_hits_come_best_first(screener: Screener) -> None:
    hits = screener.screen(Party("Orvel Quill Zelqa", birth="1980", kind=Kind.PERSON))
    assert hits[0].listed.id == "zelqa-2"
    assert [hit.score for hit in hits] == sorted(
        (hit.score for hit in hits), reverse=True
    )
    assert the_hit(hits, "zelqa-1").decision is not MATCH


def test_a_crowded_name_still_finds_the_right_person() -> None:
    crowd = [
        listed(
            str(number),
            Kind.PERSON,
            *(f"Orvel Zelqa {tail}{number}" for tail in "abcde"),
        )
        for number in range(60)
    ]
    target = listed(
        "target", Kind.PERSON, "Orvel Zelqa Quimby", birth=Birth(1963, 1963)
    )
    hits = Screener([*crowd, target]).screen(
        Party("Orvel Zelqa Quimby", birth="1963", kind=Kind.PERSON)
    )
    assert hits[0].listed.id == "target"
    assert hits[0].decision is MATCH


def test_an_empty_list_is_refused() -> None:
    with pytest.raises(ValueError, match="clears everybody"):
        Screener([])


def test_a_one_word_name_is_compared_too() -> None:
    entry = listed("x", Kind.ORGANISATION, "Veltro")
    (hit,) = Screener([entry]).screen(Party("Veltro", kind=Kind.ORGANISATION))
    assert hit.name == "Veltro"


def test_an_arabic_name_is_found_from_its_romanised_form() -> None:
    entry = listed("x", Kind.PERSON, "قلزمان الزلقاط", birth=Birth(1963, 1963, 8, 20))
    (hit,) = Screener([entry]).screen(Party("Qalzman al-Zalqat", birth="1963-08-20"))
    assert hit.decision is MATCH


def test_an_arabic_company_name_is_matched_to_itself() -> None:
    entry = listed("x", Kind.ORGANISATION, "قلزمان زلقاط")
    (hit,) = Screener([entry]).screen(Party("قلزمان زلقاط", kind=Kind.ORGANISATION))
    assert hit.decision is MATCH


def test_abdul_alone_is_not_every_abdul() -> None:
    entry = listed("x", Kind.PERSON, "Abdul Quillon", birth=Birth(1963, 1963, 8, 20))
    hits = Screener([entry]).screen(
        Party("Abd Zelqa", birth="1963-08-20", kind=Kind.PERSON)
    )
    assert all(hit.decision is not MATCH for hit in hits)


def test_names_that_repeat_or_differ_in_a_word_are_told_apart() -> None:
    entries = [
        listed("twice", Kind.PERSON, "Orvel Orvil Zelqa", birth=Birth(1963, 1963)),
        listed(
            "other", Kind.PERSON, "Orvel Zelqa Tarn Quimby", birth=Birth(1963, 1963)
        ),
    ]
    screener = Screener(entries)
    twice = screener.screen(Party("Orvil Orvel Zelqa", birth="1963", kind=Kind.PERSON))
    assert the_hit(twice, "twice").decision is MATCH
    differs = screener.screen(
        Party("Orvel Zelqa Mirabel", birth="1963", kind=Kind.PERSON)
    )
    assert all(hit.decision is not MATCH for hit in differs if hit.listed.id == "other")


def test_a_birth_or_country_that_cannot_be_read_is_reported(screener: Screener) -> None:
    party = Party(
        "Orvel Quill Zelqa", birth="unknown", countries=("Atlantis",), kind=Kind.PERSON
    )
    hit = the_hit(screener.screen(party), "zelqa-1")
    assert 'birth "unknown" was not understood, so it was not compared' in hit.evidence
    assert (
        'country "Atlantis" was not recognised, so it was not compared' in hit.evidence
    )
    assert "different listed people have this name" in hit.evidence[-1]
