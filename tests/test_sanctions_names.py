# SPDX-License-Identifier: MIT
"""Name normalisation and comparison for sanctions screening.

The names here are invented or are generic given names and surnames; none is a list
entry (ADR-0004).
"""

from __future__ import annotations

import pytest

from joinless.engine.sanctions.names import (
    acronyms,
    as_acronym,
    coarse_key,
    compare,
    name_similarity,
    name_tokens,
    phonetic_key,
    quick_similarity,
)


def test_case_and_diacritics_do_not_change_a_name() -> None:
    assert name_tokens("José MÜLLER-Ñúñez") == ("jose", "muller", "nunez")


def test_names_in_other_scripts_are_transliterated_to_latin_letters() -> None:
    assert name_tokens("Борис Кравцов") == ("boris", "kravtsov")
    greek = name_tokens("Νίκος Δημητρίου")
    assert name_similarity(greek, name_tokens("Nikos Dimitriou")) >= 0.9


def test_an_apostrophe_or_soft_sign_does_not_split_a_word() -> None:
    assert name_tokens("Dara O'Neill") == ("dara", "oneill")
    assert name_tokens("Анатольевич") == ("anatolevich",)


def test_honorifics_and_generational_suffixes_are_dropped_from_a_person() -> None:
    assert name_tokens("Dr. Tarek Velloni Jr.", kind="person") == ("tarek", "velloni")
    assert name_tokens("Shaykh Haji Omar Faradi", kind="person") == ("omar", "faradi")


def test_a_name_that_is_only_an_honorific_is_kept() -> None:
    assert name_tokens("Captain", kind="person") == ("captain",)


def test_an_organisation_keeps_honorific_like_words_inside_its_name() -> None:
    assert name_tokens("General Velloni Works", kind="organization") == (
        "general",
        "velloni",
        "works",
    )


def test_a_leading_honorific_is_dropped_when_the_kind_is_unknown() -> None:
    assert name_tokens("Mr Tarek Velloni") == ("tarek", "velloni")


@pytest.mark.parametrize(
    "raw",
    [
        "Varokin Trading LLC",
        "VAROKIN TRADING CO., LTD.",
        "OOO Varokin Trading",
        "Varokin Trading GmbH",
        "Varokin Trading Limited Liability Company",
        "Varokin Trading S.A.",
        "Obshchestvo s Ogranichennoy Otvetstvennostyu Varokin Trading",
        "Varokin Trading S.A. de C.V.",
        "Varokin Trading SAL",
        "Varokin Trading DMCC",
        "Varokin Trading PTC",
    ],
)
def test_legal_forms_are_dropped_from_either_end_of_an_organisation(raw: str) -> None:
    assert name_tokens(raw, kind="organization") == ("varokin", "trading")


def test_a_legal_form_word_inside_a_person_name_is_kept() -> None:
    assert name_tokens("Ana Sa", kind="person") == ("ana", "sa")


def test_a_name_made_only_of_a_legal_form_is_kept() -> None:
    assert name_tokens("Limited", kind="organization") == ("limited",)


def test_an_empty_name_has_no_tokens() -> None:
    assert name_tokens(" -- ") == ()


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("mohammed", "muhammad"),
        ("mohamad", "mohammed"),
        ("hussein", "husayn"),
        ("yevgeny", "evgeniy"),
        ("ivanov", "iwanow"),
        ("ivanov", "ivanoff"),
        ("kaddafi", "qadhafi"),
        ("abdullah", "abdulla"),
        ("philip", "filip"),
        ("tchernov", "chernov"),
        ("cesar", "sesar"),
        ("quorum", "kvorum"),
        ("petrou", "petrov"),
        ("marshalau", "marshalov"),
        ("shautsou", "shevtsov"),
    ],
)
def test_transliteration_variants_share_a_phonetic_key(a: str, b: str) -> None:
    assert phonetic_key(a) == phonetic_key(b)


@pytest.mark.parametrize(("a", "b"), [("smith", "jones"), ("ivanov", "petrov")])
def test_different_names_have_different_phonetic_keys(a: str, b: str) -> None:
    assert phonetic_key(a) != phonetic_key(b)


def test_a_token_without_letters_has_an_empty_phonetic_key() -> None:
    assert phonetic_key("1234") == ""


def _sim(a: str, b: str) -> float:
    return name_similarity(name_tokens(a), name_tokens(b))


def test_identical_names_score_one_whatever_their_word_order() -> None:
    assert _sim("Tarek Velloni", "VELLONI, Tarek") == pytest.approx(1.0)


def test_transliterated_spellings_of_one_name_score_high() -> None:
    assert _sim("Muammar Kaddafi", "Moammar Qadhafi") >= 0.85


def test_an_initial_matches_the_name_it_abbreviates() -> None:
    full = _sim("Tarek Velloni", "Tarek Velloni")
    initial = _sim("T. Velloni", "Tarek Velloni")
    assert 0.85 <= initial < full


def test_an_initial_does_not_match_a_name_with_another_first_letter() -> None:
    assert _sim("K. Velloni", "Tarek Velloni") < _sim("T. Velloni", "Tarek Velloni")


def test_an_omitted_middle_name_costs_little() -> None:
    assert _sim("Omar Faradi", "Omar Rashid Faradi") >= 0.8


def test_a_middle_name_the_list_records_costs_less_than_one_the_query_adds() -> None:
    listed = name_tokens("Omar Rashid Faradi")
    assert name_similarity(name_tokens("Omar Faradi"), listed) > name_similarity(
        listed, name_tokens("Omar Faradi")
    )


def test_an_omitted_patronymic_costs_less_than_an_omitted_given_name() -> None:
    patronymic = _sim("Boris Kravtsov", "Boris Ilyich Kravtsov")
    given = _sim("Boris Kravtsov", "Boris Pavel Kravtsov")
    assert given < patronymic
    assert patronymic >= 0.9


def test_a_surname_alone_is_weaker_evidence_than_the_full_name() -> None:
    assert _sim("Faradi", "Omar Faradi") < 0.85


def test_particles_written_together_or_apart_score_high() -> None:
    assert _sim("Abd al Karimov", "Abdalkarimov") >= 0.85


def test_unrelated_names_score_low() -> None:
    assert _sim("Tarek Velloni", "Brigitta Osterhagen") < 0.5


def test_a_typo_scores_below_the_exact_name_but_above_an_unrelated_one() -> None:
    typo = _sim("Tarek Veloni", "Tarek Velloni")
    assert _sim("Tarek Velloni", "Brigitta Osterhagen") < typo < 1.0
    assert typo >= 0.9


def test_an_empty_name_scores_zero() -> None:
    assert name_similarity((), ("tarek",)) == 0.0


def test_token_weights_make_a_common_token_count_for_less() -> None:
    q, c = name_tokens("Ali Velloni"), name_tokens("Ali Osterhagen")
    plain = name_similarity(q, c)
    weighted = name_similarity(q, c, weight=lambda t: 0.2 if t == "ali" else 1.0)
    assert weighted < plain


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("jong", "chong"),  # Korean romanisations
        ("bak", "pak"),
        ("haidukevich", "gaidukevich"),  # Belarusian and Ukrainian h, Russian g
        ("tekhkrim", "techcrim"),  # kh and ch for the same sound
        ("zabih", "sabih"),
    ],
)
def test_voicing_and_romanisation_differences_share_a_coarse_key(
    a: str, b: str
) -> None:
    assert coarse_key(a) == coarse_key(b)


def test_unrelated_words_have_different_coarse_keys() -> None:
    assert coarse_key("velloni") != coarse_key("osterhagen")
    assert coarse_key("") == ""


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("aleh", "oleg"),
        ("ihar", "igor"),
        ("uladzimir", "vladimir"),
        ("volodymyr", "vladimir"),
        ("dzmitry", "dmitriy"),
        ("siarhei", "sergey"),
        ("mikalai", "nikolay"),
        ("yauhen", "yevgeny"),
        ("aliaksandr", "aleksandr"),
        ("oleksandr", "alexander"),
        ("yusuf", "youssef"),
        ("ibrahim", "ebrahim"),
    ],
)
def test_spellings_of_one_given_name_in_neighbouring_languages_score_high(
    a: str, b: str
) -> None:
    assert name_similarity((a, "velloni"), (b, "velloni")) >= 0.95


def test_a_patronymic_in_belarusian_and_russian_spelling_scores_high() -> None:
    assert _sim("Aleh Uladzimiravich Petrou", "Oleg Vladimirovich Petrov") >= 0.9


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Haidar Abdelghaffar", "Haidar Abdul Ghaffar"),
        ("Hassan Jamaleddine", "Hasan Jamal al Din"),
        ("Lin Jing He", "Jinghe Lin"),
        ("Zebih Ullah Vahap", "Zabihullah Wahab"),
    ],
)
def test_a_compound_written_as_one_word_aligns_with_its_parts(a: str, b: str) -> None:
    assert _sim(a, b) >= 0.88


def test_korean_romanisations_of_one_name_score_high() -> None:
    assert _sim("Jong Chol Ri", "Chong Chol Ri") >= 0.9


def test_an_acronym_is_the_initials_of_a_name_with_and_without_minor_words() -> None:
    assert acronyms(("national", "iranian", "oil")) == {"nio"}
    assert acronyms(("party", "of", "the", "velloni")) == {"pv", "potv"}
    assert acronyms(("velloni",)) == set()


def test_a_query_that_is_a_listed_names_acronym_is_reported_as_such() -> None:
    hit = compare(("vtc",), ("velloni", "trading", "cooperative"))
    assert hit.acronym
    assert not compare(("vtx",), ("velloni", "trading", "cooperative")).acronym
    assert compare(("velloni", "trading", "cooperative"), ("vtc",)).acronym


def test_a_comparison_reports_how_much_of_each_name_was_matched() -> None:
    c = compare(name_tokens("Omar Faradi"), name_tokens("Omar Rashid Faradi"))
    assert c.query_coverage == pytest.approx(1.0)
    assert 0.0 < c.listed_coverage < 1.0
    assert c.weakest_pair == pytest.approx(1.0)
    assert c.score == name_similarity(
        name_tokens("Omar Faradi"), name_tokens("Omar Rashid Faradi")
    )
    assert len(c.features()) == len(c.FEATURES)


def test_an_empty_name_compares_as_nothing_matched() -> None:
    c = compare((), ("tarek",))
    assert c.score == 0.0
    assert c.query_coverage == 0.0


def test_initials_written_apart_are_read_as_an_acronym() -> None:
    assert as_acronym(("v", "t", "c")) == "vtc"
    assert as_acronym(("velloni", "trading")) is None
    assert compare(("v", "t", "c"), ("velloni", "trading", "cooperative")).acronym


def test_the_quick_similarity_ranks_like_the_full_one_on_plain_names() -> None:
    q = name_tokens("Tarek Velloni")
    assert quick_similarity(q, name_tokens("VELLONI, Tarek")) == pytest.approx(1.0)
    assert quick_similarity(name_tokens("T Velloni"), q) >= 0.85
    assert quick_similarity(q, name_tokens("Brigitta Osterhagen")) < 0.5
    assert quick_similarity((), q) == 0.0


def test_a_word_that_ends_another_aligns_with_it() -> None:
    # A compound surname or a name with its first part left out: Kader, Abdelkader.
    c = compare(("kader", "velloni"), ("abdelkader", "velloni"))
    assert c.query_coverage == pytest.approx(1.0)
    assert c.weakest_pair >= 0.8
    assert compare(("der", "velloni"), ("abdelkader", "velloni")).query_coverage < 1


def test_short_romanised_syllables_differing_in_voicing_align() -> None:
    c = compare(("yon", "kun", "chon"), ("yun", "gun", "jon"))
    assert c.query_coverage == pytest.approx(1.0)
    assert c.weakest_pair >= 0.86


def test_belarusian_feminine_patronymics_are_read_as_patronymics() -> None:
    russian = name_tokens("Yekaterina Aleksandrovna Fedosenko", "person")
    belarusian = name_tokens("Katsyaryna Alyaksandrauna Fedasenka", "person")
    assert name_similarity(russian, belarusian) >= 0.9


def test_a_comparison_reports_the_letters_and_length_of_its_weakest_pair() -> None:
    c = compare(("tarek", "velloni"), ("tareq", "veloni"))
    assert c.weakest_letters < 1.0
    assert c.weakest_length == 5
    assert 0.0 < c.mean_pair < 1.0
    assert c.rarest_aligned == pytest.approx(1.0)


def test_arabic_script_keeps_the_vowels_its_letters_write() -> None:
    # anyascii drops alif and writes waw and yeh as w and y; read as vowels instead.
    assert name_tokens("محمد علي") == ("mhmd", "ali")
    assert name_tokens("نور الله") == ("nur", "allh")
    assert name_tokens("وليد") == ("wlid",)
    assert _sim("عبد الكريم", "Abdul Karim") >= 0.85
    assert _sim("فاطمة", "Fatima") >= 0.88


def test_chinese_and_korean_characters_are_read_one_syllable_each() -> None:
    assert name_tokens("王小明") == ("wang", "xiao", "ming")
    assert _sim("王小明", "Xiaoming Wang") >= 0.88
    assert _sim("김민준", "Kim Min Jun") >= 0.85


def test_an_ampersand_is_the_word_and() -> None:
    assert name_tokens("Varokin & Velloni") == name_tokens("Varokin and Velloni")
