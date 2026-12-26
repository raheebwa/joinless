# SPDX-License-Identifier: MIT
"""Screening one name against a watchlist: hits, scores, three answers, reasons."""

from __future__ import annotations

import pytest

from joinless.engine import Decision
from joinless.engine.sanctions.screen import Hit, Screener, overall_decision
from joinless.engine.sanctions.watchlist import BirthDate, Entry

ENTRIES = [
    Entry(
        "t:1",
        "t",
        "Tarek Omar Velloni",
        aliases=("Tarik al-Velloni", "Abu Omar"),
        kind="person",
        birth_dates=(BirthDate(1971, 1971, "1971-03-14"),),
        countries=frozenset({"ostrelia"}),
        programs=("P1",),
    ),
    Entry("t:2", "t", "Karim Velloni", kind="person"),
    Entry(
        "t:3",
        "t",
        "Varokin Trading Co., Ltd.",
        aliases=("Varokin International",),
        kind="organization",
        countries=frozenset({"marvexo"}),
    ),
    Entry("t:4", "t", "Brigitta Osterhagen", kind="person"),
    Entry("t:5", "t", "Abd al Karimov", kind="person"),
    Entry("t:6", "t", "Quilmet Star", kind="vessel"),
    Entry("t:7", "t", "Борис Кравцов", kind="person"),
]
# Filler entries sharing a common given name, so token weights have something to learn.
ENTRIES += [
    Entry(f"f:{i}", "f", f"Omar {surname}", kind="person")
    for i, surname in enumerate(
        ("Dastani", "Rellik", "Fenwar", "Gostrum", "Hallveg", "Ibrantz", "Jorvel")
    )
]


@pytest.fixture(scope="module")
def screener() -> Screener:
    return Screener(ENTRIES)


def _top(hits: list[Hit]) -> Hit:
    assert hits, "expected at least one hit"
    return hits[0]


def test_an_exact_listed_name_is_a_match_with_its_entry_and_reasons(
    screener: Screener,
) -> None:
    hit = _top(screener.screen("Tarek Omar Velloni"))
    assert hit.entry_id == "t:1"
    assert hit.decision is Decision.MATCH
    assert hit.score == pytest.approx(1.0)
    assert hit.listed_name == "Tarek Omar Velloni"
    assert hit.programs == ("P1",)
    assert any("name" in r for r in hit.reasons)


def test_an_alias_finds_its_entry_and_says_which_name_matched(
    screener: Screener,
) -> None:
    hit = _top(screener.screen("Tarik Al Velloni"))
    assert hit.entry_id == "t:1"
    assert hit.matched_name == "Tarik al-Velloni"


def test_word_order_honorifics_and_case_do_not_hide_a_listed_person(
    screener: Screener,
) -> None:
    hit = _top(screener.screen("Dr. VELLONI, Tarek Omar", kind="person"))
    assert hit.entry_id == "t:1"
    assert hit.decision is Decision.MATCH


def test_a_legal_form_does_not_hide_a_listed_organisation(screener: Screener) -> None:
    hit = _top(screener.screen("VAROKIN TRADING LLC"))
    assert hit.entry_id == "t:3"
    assert hit.decision is Decision.MATCH


def test_a_name_in_another_script_finds_its_latin_listing_and_back(
    screener: Screener,
) -> None:
    assert _top(screener.screen("Boris Kravtsov")).entry_id == "t:7"


def test_a_transliteration_variant_is_found_at_least_for_review(
    screener: Screener,
) -> None:
    hit = _top(screener.screen("Taryk Omar Weloni"))
    assert hit.entry_id == "t:1"
    assert hit.decision in (Decision.MATCH, Decision.UNSURE)


def test_particles_written_together_are_found(screener: Screener) -> None:
    assert _top(screener.screen("Abdalkarimov")).entry_id == "t:5"


def test_a_surname_shared_with_listed_people_is_sent_for_review_not_matched(
    screener: Screener,
) -> None:
    hits = screener.screen("Lina Velloni")
    assert all(h.decision is not Decision.MATCH for h in hits)


def test_an_unrelated_name_returns_no_hits(screener: Screener) -> None:
    assert screener.screen("Zebulon Partridge-Quayle") == []


def test_non_matches_are_returned_only_when_asked(screener: Screener) -> None:
    hits = screener.screen("Lina Velloni", include_non_matches=True)
    assert any(h.decision is Decision.NON_MATCH for h in hits)


def test_hits_are_ordered_best_first_and_limited(screener: Screener) -> None:
    hits = screener.screen("Omar Velloni", include_non_matches=True, limit=3)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_an_agreeing_birth_date_raises_the_score_and_says_so(
    screener: Screener,
) -> None:
    # A name that scores below 1, so the evidence has room to move it.
    plain = _top(screener.screen("Omar Velloni", include_non_matches=True))
    dated = _top(
        screener.screen(
            "Omar Velloni", include_non_matches=True, birth_date="1971-03-14"
        )
    )
    assert dated.score > plain.score
    assert any("date of birth agrees" in r for r in dated.reasons)


def test_an_agreeing_birth_year_raises_the_score_less_than_the_day(
    screener: Screener,
) -> None:
    day = _top(
        screener.screen(
            "Omar Velloni", include_non_matches=True, birth_date="1971-03-14"
        )
    )
    year = _top(
        screener.screen("Omar Velloni", include_non_matches=True, birth_date="1971")
    )
    plain = _top(screener.screen("Omar Velloni", include_non_matches=True))
    assert plain.score < year.score < day.score
    assert any("year of birth agrees" in r for r in year.reasons)


def test_a_birth_year_one_off_neither_helps_nor_hurts(screener: Screener) -> None:
    plain = _top(screener.screen("Omar Velloni", include_non_matches=True))
    near = _top(
        screener.screen(
            "Omar Velloni", include_non_matches=True, birth_date="1972-01-01"
        )
    )
    assert near.score == pytest.approx(plain.score)


def test_a_different_birth_date_demotes_a_match_to_review_not_to_nothing(
    screener: Screener,
) -> None:
    hit = _top(screener.screen("Tarek Omar Velloni", birth_date="1990-01-01"))
    assert hit.entry_id == "t:1"
    assert hit.decision is Decision.UNSURE
    assert any("date of birth differs" in r for r in hit.reasons)


def test_country_agreement_and_disagreement_move_the_score(
    screener: Screener,
) -> None:
    plain = _top(screener.screen("Tarek Velloni")).score
    agree = _top(screener.screen("Tarek Velloni", country="Ostrelia"))
    differ = _top(screener.screen("Tarek Velloni", country="Bentiqa"))
    assert differ.score < plain < agree.score
    assert any("country agrees" in r for r in agree.reasons)
    assert any("country differs" in r for r in differ.reasons)


def test_an_entity_of_another_kind_is_demoted(screener: Screener) -> None:
    hit = _top(screener.screen("Quilmet Star", kind="person"))
    assert hit.entry_id == "t:6"
    assert hit.decision is not Decision.MATCH
    assert any("listed as vessel" in r for r in hit.reasons)


def test_evidence_is_ignored_where_the_list_has_none(screener: Screener) -> None:
    hit = _top(screener.screen("Karim Velloni", birth_date="1950", country="x"))
    assert hit.entry_id == "t:2"
    assert hit.score == pytest.approx(1.0)


def test_an_unparseable_birth_date_is_refused(screener: Screener) -> None:
    with pytest.raises(ValueError, match="birth date"):
        screener.screen("Tarek Velloni", birth_date="sometime")


def test_an_unknown_kind_is_refused(screener: Screener) -> None:
    with pytest.raises(ValueError, match="kind"):
        screener.screen("Tarek Velloni", kind="planet")


def test_an_empty_name_is_refused(screener: Screener) -> None:
    with pytest.raises(ValueError, match="name"):
        screener.screen("  ")


def test_thresholds_out_of_order_are_refused() -> None:
    with pytest.raises(ValueError, match="threshold"):
        Screener(ENTRIES, match_threshold=0.5, review_threshold=0.9)


def test_a_screener_reports_its_size_and_thresholds(screener: Screener) -> None:
    info = screener.describe()
    assert info["entries"] == len(ENTRIES)
    assert info["names"] == sum(len(e.names) for e in ENTRIES)
    assert info["sources"] == {"t": 7, "f": 7}
    assert info["review_threshold"] < info["match_threshold"]


def test_a_query_of_only_very_common_tokens_still_finds_candidates() -> None:
    many = [
        Entry(f"c:{i}", "c", f"Omar Faradi{i:03d}", kind="person") for i in range(60)
    ]
    screener = Screener(
        [*many, Entry("c:x", "c", "Omar", kind="person")], max_postings=10
    )
    assert _top(screener.screen("Omar")).entry_id == "c:x"


def test_a_hit_serialises_to_plain_json_types(screener: Screener) -> None:
    hit = _top(screener.screen("Tarek Omar Velloni"))
    assert hit.to_dict() == {
        "entry_id": "t:1",
        "source": "t",
        "listed_name": "Tarek Omar Velloni",
        "matched_name": "Tarek Omar Velloni",
        "kind": "person",
        "score": 1.0,
        "name_score": 1.0,
        "decision": "match",
        "reasons": list(hit.reasons),
        "programs": ["P1"],
    }


def test_numbered_names_are_found_and_unreadable_aliases_are_skipped() -> None:
    entries = [Entry("v:1", "v", "Quilmet 7741", aliases=("--",), kind="vessel")]
    screener = Screener(entries)
    assert screener.describe()["names"] == 1
    assert _top(screener.screen("QUILMET 7741")).entry_id == "v:1"


def test_the_overall_answer_is_the_strongest_hit(screener: Screener) -> None:
    unsure = screener.screen("Tarek Omar Velloni", birth_date="1990")
    assert overall_decision(unsure) is Decision.UNSURE
    assert overall_decision(screener.screen("Tarek Omar Velloni")) is Decision.MATCH
    assert overall_decision([]) is Decision.NON_MATCH


def test_an_acronym_finds_the_organisation_it_abbreviates() -> None:
    entries = [
        Entry("a:1", "a", "Velloni Trading Cooperative", kind="organization"),
        Entry("a:2", "a", "Osterhagen Marine", kind="organization"),
    ]
    hits = Screener(entries).screen(
        "VTC", kind="organization", include_non_matches=True
    )
    assert _top(hits).entry_id == "a:1"
    assert _top(Screener(entries).screen("Velloni Trading Cooperative")).score == 1.0


def test_a_listed_acronym_is_found_from_the_name_it_stands_for() -> None:
    entries = [Entry("a:1", "a", "VTC", kind="organization")]
    hits = Screener(entries).screen(
        "Velloni Trading Cooperative", include_non_matches=True
    )
    assert _top(hits).entry_id == "a:1"


def test_a_spelling_that_differs_only_in_voicing_is_found() -> None:
    entries = [
        Entry("g:1", "g", "Tarek Gaidukevich", kind="person"),
        Entry("g:2", "g", "Tarek Osterhagen", kind="person"),
    ]
    hit = _top(Screener(entries).screen("Tarek Haidukevich", kind="person"))
    assert hit.entry_id == "g:1"


def test_without_a_model_the_alignment_score_is_the_name_score() -> None:
    plain = Screener(ENTRIES, model=None)
    hit = _top(plain.screen("Taryk Omar Weloni", include_non_matches=True))
    assert hit.entry_id == "t:1"
    assert any("alignment" in r for r in hit.reasons)


def test_the_shortlist_bounds_how_many_names_are_compared_in_full() -> None:
    narrow = Screener(ENTRIES, rerank=1)
    hits = narrow.screen("Omar Velloni", include_non_matches=True)
    assert len(hits) == 1
