# SPDX-License-Identifier: MIT
"""The synthetic alias evaluation: cases built from a list, and what is reported."""

from __future__ import annotations

import pytest

from joinless.engine.sanctions.evaluation import (
    Case,
    Scored,
    build_cases,
    report,
    same_name_spelled_differently,
    score_cases,
    split_of,
    threshold_for_recall,
    threshold_for_review_rate,
)
from joinless.engine.sanctions.names import name_tokens
from joinless.engine.sanctions.screen import Screener
from joinless.engine.sanctions.watchlist import Entry

GIVEN = ("Tarek", "Brigitta", "Karim", "Lina", "Omar", "Dara", "Ilse", "Pavel")
SURNAMES = ("Velloni", "Osterhagen", "Faradi", "Kravtsov", "Dastani", "Rellik")


def _entries() -> list[Entry]:
    people = [
        Entry(
            f"p:{i}",
            "t",
            f"{GIVEN[i % len(GIVEN)]} {SURNAMES[i % len(SURNAMES)]}",
            aliases=(
                f"{GIVEN[i % len(GIVEN)]}e {SURNAMES[i % len(SURNAMES)]}i",
                # A duplicate of the primary after normalisation: never held out.
                f"{SURNAMES[i % len(SURNAMES)].upper()}, {GIVEN[i % len(GIVEN)]}",
            ),
            kind="person",
        )
        for i in range(24)
    ]
    companies = [
        Entry(
            f"o:{i}",
            "t",
            f"Varokin {w} {v} Trading LLC",
            aliases=(f"Zundrel {w} Holdings",),
            kind="organization",
        )
        for i, (w, v) in enumerate(
            zip(
                ("Alpha", "Borean", "Cetra", "Dovel", "Ermin", "Fasto"),
                ("Kesto", "Lumo", "Mirat", "Nolve", "Pexa", "Rundo"),
                strict=True,
            )
        )
    ]
    single = [Entry("s:1", "t", "Quilmet", kind="vessel")]
    return [*people, *companies, *single]


def test_the_split_is_fixed_by_the_entry_id_and_uses_both_halves() -> None:
    ids = [f"e:{i}" for i in range(200)]
    assert [split_of(i) for i in ids] == [split_of(i) for i in ids]
    assert {split_of(i) for i in ids} == {"dev", "test"}


def test_one_alias_per_entry_is_held_out_and_removed_from_the_list() -> None:
    entries = _entries()
    reduced, cases = build_cases(entries, seed=3)
    positives = [c for c in cases if c.truth is not None]
    by_id = {e.id: e for e in reduced}
    assert len({c.truth for c in positives}) == len(positives)
    for case in positives:
        assert case.truth is not None
        assert case.query not in by_id[case.truth].names
        original = next(e for e in entries if e.id == case.truth)
        assert case.query in original.aliases
    assert by_id["s:1"] == entries[-1]


def test_an_alias_equal_to_the_primary_after_normalisation_is_never_held_out() -> None:
    _, cases = build_cases(_entries(), seed=3)
    for case in cases:
        if case.truth and case.truth.startswith("p:"):
            assert "," not in case.query


def test_negatives_are_on_no_list_and_share_tokens_with_listed_names() -> None:
    entries = _entries()
    _, cases = build_cases(entries, seed=3)
    listed = {tuple(sorted(name_tokens(n, e.kind))) for e in entries for n in e.names}
    vocabulary = {t for e in entries for n in e.names for t in name_tokens(n, e.kind)}
    negatives = [c for c in cases if c.truth is None]
    assert {c.family for c in negatives} == {
        "negative:surname-swap",
        "negative:word-swap",
    }
    for case in negatives:
        tokens = name_tokens(case.query, case.kind)
        assert tuple(sorted(tokens)) not in listed
        assert set(tokens) <= vocabulary


def test_spelling_variants_and_different_names_are_told_apart() -> None:
    _, cases = build_cases(_entries(), seed=3)
    variants = {c.truth: c.variant for c in cases if c.truth}
    assert variants["p:0"] is True
    assert variants["o:0"] is False


def _toks(name: str) -> tuple[str, ...]:
    return name_tokens(name, "person")


def test_a_respelling_of_every_word_is_the_same_name() -> None:
    assert same_name_spelled_differently(_toks("Tarek Velloni"), _toks("Tareq Veloni"))
    # Words the shorter name omits do not make it a different name.
    assert same_name_spelled_differently(
        _toks("Tarek Velloni"), _toks("Tarek Omar Velloni")
    )
    # An initial stands for its word.
    assert same_name_spelled_differently(_toks("T Velloni"), _toks("Tarek Velloni"))


def test_a_changed_surname_is_not_the_same_name_however_alike_the_letters() -> None:
    # The given names are shared, so the letters of the two are alike as a whole,
    # but one word has no counterpart: a changed surname, which a name comparison
    # cannot tell from a different person's.
    married = _toks("Brigitta Ilse Osterhagen")
    maiden = _toks("Brigitta Ilse Kravtsov")
    assert not same_name_spelled_differently(married, maiden)


def test_long_words_must_be_more_alike_than_short_ones_to_be_counterparts() -> None:
    # Two long words share half their letters by chance far more often than two
    # short ones: "farova" and "tinkurova" are 0.53 alike, "pak" and "bak" 0.67.
    assert not same_name_spelled_differently(
        _toks("Lina Farova"), _toks("Lina Tinkurova")
    )
    assert same_name_spelled_differently(_toks("Dara Pak"), _toks("Dara Bak"))
    assert same_name_spelled_differently(("tareq",), ("tarek",))


def test_a_name_without_words_is_no_spelling_of_anything() -> None:
    assert not same_name_spelled_differently((), _toks("Tarek Velloni"))


def test_cases_carry_their_stratum_and_the_previous_letters_criterion() -> None:
    entries = [
        Entry(
            "p:1",
            "t",
            "Brigitta Ilse Osterhagen",
            aliases=("Brigitta Ilse Kravtsov",),
            kind="person",
        ),
        Entry("p:2", "t", "Tarek Velloni", aliases=("Tareq Veloni",), kind="person"),
        Entry("p:3", "t", "Omar Faradi", aliases=("Pavel Rellik",), kind="person"),
    ]
    _, cases = build_cases(entries, seed=0)
    by_truth = {c.truth: c for c in cases if c.truth}
    assert by_truth["p:1"].stratum == "partly-different"
    assert by_truth["p:1"].similar_letters is True
    assert by_truth["p:1"].variant is False
    assert by_truth["p:2"].stratum == "spelling-variant"
    assert by_truth["p:2"].variant is True
    assert by_truth["p:3"].stratum == "different-name"
    assert by_truth["p:3"].similar_letters is False


def test_the_same_seed_builds_the_same_cases() -> None:
    assert build_cases(_entries(), seed=5) == build_cases(_entries(), seed=5)


def _scored(
    truth: str | None,
    split: str,
    true: float,
    other: float,
    kind: str | None = None,
    stratum: str = "spelling-variant",
) -> Scored:
    if truth is None:
        stratum = ""
    case = Case("q", kind, truth, split, "f", stratum, similar_letters=bool(stratum))
    return Scored(case, true, other, true > other)


def test_a_review_rate_threshold_lets_through_at_most_that_share_of_negatives() -> None:
    scored = [_scored(None, "dev", 0.0, s / 100) for s in range(100)]
    t = threshold_for_review_rate(scored, 0.05)
    flagged = sum(s.best_other >= t for s in scored)
    assert flagged == 5
    assert threshold_for_review_rate(scored, 1.0) == 0.0


def test_a_recall_threshold_keeps_at_least_that_share_of_positives() -> None:
    scored = [_scored("x", "dev", s / 10, 0.0) for s in range(10)]
    t = threshold_for_recall(scored, 0.75)
    assert sum(s.true_score >= t for s in scored) >= 7.5
    assert threshold_for_recall([], 0.9) == 0.0


def test_the_report_chooses_thresholds_on_dev_and_measures_on_test() -> None:
    dev = [_scored(None, "dev", 0.0, s / 10) for s in range(10)]
    dev += [_scored("x", "dev", 0.95, 0.0)]
    test = [_scored(None, "test", 0.0, 0.99), _scored("y", "test", 0.5, 0.0)]
    result = report([*dev, *test], match_threshold=0.9, review_threshold=0.4)
    row = result["at_review_rates"][2]  # 2%: nothing on dev may be flagged
    assert row["dev"]["review_rate"] == 0.0
    assert row["test"]["review_rate"] == 1.0  # the test negative scores 0.99
    assert row["test"]["recall"] == 0.0
    assert result["at_thresholds"]["review"]["test"]["recall"] == 1.0
    assert result["test_recall_at_review_by_stratum"]["spelling-variant"] == 1.0
    assert result["test_recall_at_review_by_stratum"]["different-name"] == 0.0
    assert result["test_recall_at_review_by_stratum"]["similar-letters"] == 1.0
    assert result["cases"] == {"dev:f": 11, "test:f": 2}


def test_screening_the_cases_finds_most_held_out_spelling_variants() -> None:
    reduced, cases = build_cases(_entries(), seed=3)
    progress: list[int] = []
    scored = score_cases(Screener(reduced), cases, progress=progress.append)
    assert progress[-1] == len(cases)
    variants = [s for s in scored if s.case.truth and s.case.variant]
    assert variants
    assert sum(s.top_is_true for s in variants) >= 0.8 * len(variants)
    assert score_cases(Screener(reduced), cases[:3]) == scored[:3]
    result = report(scored, match_threshold=0.95, review_threshold=0.8)
    assert 0.0 <= result["test_top1_accuracy"] <= 1.0


def test_recall_is_reported_per_kind_and_stratum_at_each_review_rate() -> None:
    dev = [_scored(None, "dev", 0.0, s / 100) for s in range(100)]
    test = [
        _scored("a", "test", 0.995, 0.0, "person"),
        _scored("b", "test", 0.5, 0.0, "person"),
        _scored("c", "test", 0.995, 0.0, "organization", "partly-different"),
    ]
    result = report([*dev, *test], match_threshold=0.9, review_threshold=0.4)
    rows = result["test_at_review_rates_by_kind_and_stratum"]
    assert [r["target_review_rate"] for r in rows] == [0.005, 0.01, 0.02, 0.05, 0.1]
    one_percent = rows[1]
    assert one_percent["threshold"] == pytest.approx(0.98, abs=1e-6)
    assert one_percent["recall"]["person"]["spelling-variant"] == 0.5
    assert one_percent["recall"]["organization"]["partly-different"] == 1.0
    assert one_percent["positives"]["person"]["spelling-variant"] == 2
    assert "different-name" not in one_percent["recall"]["person"]


def test_an_empty_set_of_cases_reports_zero_rates() -> None:
    result = report([], match_threshold=0.9, review_threshold=0.5)
    assert result["at_thresholds"]["match"]["test"] == {
        "threshold": 0.9,
        "recall": 0.0,
        "review_rate": 0.0,
        "positives": 0,
        "negatives": 0,
    }
    assert result["test_top1_accuracy"] == pytest.approx(0.0)
