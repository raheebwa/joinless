# SPDX-License-Identifier: MIT
"""A synthetic screening evaluation built from a watchlist's own aliases.

**This is not the OpenSanctions benchmark**, and it uses no labelled data. OpenSanctions
Pairs is licensed CC BY-NC and gated, so it is not used here. Instead the evaluation is
built from the public lists themselves:

- **Positives.** For each entry with at least one alias that differs from its other
  names after normalisation, one such alias is held out: it is removed from the
  entry, and screened as the query. Finding the entry from its remaining names is a
  hit. Held-out aliases are real alternative spellings and names published by the
  list's own authors (transliterations, former names, short forms, scripts).
- **Negatives.** Names that are on no list but are built from list tokens, so they
  are hard: a person's given names with another listed person's surname, or an
  organisation's name with its rarest word swapped for another organisation's. Any
  that equals a listed name after normalisation is dropped. Real customer names are
  mostly far less like the list, so the review rates measured here are pessimistic.

Positives are also reported in three strata, fixed by the case and not by the
screener (:func:`same_name_spelled_differently`):

- a **spelling variant** is an alias every word of which, or of the entry's remaining
  name it is compared with, whichever has fewer words, has a counterpart in the other:
  a word whose letters have an Indel similarity of at least 0.5 to it (0.6 when both
  words have five letters or more), or its initial.
  Words the shorter name lacks are allowed (a middle name left out).
- **partly different**: not a spelling variant, but the letters of the whole names
  (tokens sorted and joined) have an Indel similarity of at least 0.6. Mostly a word
  replaced: a changed surname, another first name, a different company word. This was
  counted as a spelling variant in the first run record; ``similar_letters`` keeps that
  criterion so the two can be compared.
- **different name** (a former name, a translation, a nickname): neither, which no
  name comparison can be expected to find.

Entries are split into a **development** and a **test** half by a hash of their id.
Thresholds are chosen on development cases only and reported on test cases.

Measured, per split: **recall** (share of positives whose entry scores at or above a
threshold) against the **review rate** (share of negatives with any hit at or above
it, i.e. clean customers sent to review), at fixed review rates and at given
thresholds.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from rapidfuzz.distance import Indel

from joinless.engine.sanctions.names import name_tokens
from joinless.engine.sanctions.screen import Screener
from joinless.engine.sanctions.watchlist import Entry

REVIEW_RATES = (0.005, 0.01, 0.02, 0.05, 0.10)
VARIANT_SIMILARITY = 0.6
WORD_SIMILARITY = 0.5
LONG_WORD_SIMILARITY = 0.6
SHORT_WORD = 4
STRATA = ("spelling-variant", "partly-different", "different-name")


@dataclass(frozen=True, slots=True)
class Case:
    """One query: ``truth`` is the entry id it should find, or None for a negative."""

    query: str
    kind: str | None
    truth: str | None
    split: str
    family: str
    stratum: str = ""
    similar_letters: bool = False

    @property
    def variant(self) -> bool:
        """Whether the held-out alias is a spelling variant (see the module doc)."""
        return self.stratum == STRATA[0]


def split_of(entry_id: str) -> str:
    """``dev`` or ``test``, fixed by the entry id alone."""
    digest = hashlib.sha256(entry_id.encode("utf-8")).digest()
    return "dev" if digest[0] % 2 == 0 else "test"


def _key(tokens: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(tokens))


def _words_alike(a: str, b: str) -> float:
    """The Indel similarity of two words, or -1 when they are not counterparts."""
    if len(a) == 1 or len(b) == 1:
        return 1.0 if a[0] == b[0] else -1.0
    score = Indel.normalized_similarity(a, b)
    short = min(len(a), len(b)) <= SHORT_WORD
    needed = WORD_SIMILARITY if short else LONG_WORD_SIMILARITY
    return score if score >= needed else -1.0


def same_name_spelled_differently(a: Sequence[str], b: Sequence[str]) -> bool:
    """Whether every word of the shorter of two token sequences has a counterpart
    in the other: a distinct word whose letters are at least ``WORD_SIMILARITY``
    alike (``LONG_WORD_SIMILARITY`` when both words are longer than ``SHORT_WORD``
    letters, since long words share half their letters by chance more often), or
    its initial. Pairs are taken best first."""
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if not short:
        return False
    cells = sorted(
        (
            (_words_alike(s, t), i, j)
            for i, s in enumerate(short)
            for j, t in enumerate(long)
        ),
        reverse=True,
    )
    used_s: set[int] = set()
    used_l: set[int] = set()
    for score, i, j in cells:
        if score < 0:
            break
        if i not in used_s and j not in used_l:
            used_s.add(i)
            used_l.add(j)
    return len(used_s) == len(short)


def build_cases(
    entries: Sequence[Entry], *, seed: int = 0
) -> tuple[list[Entry], list[Case]]:
    """The watchlist with held-out aliases removed, and the cases to screen."""
    rng = random.Random(seed)
    listed = {_key(name_tokens(n, e.kind)) for e in entries for n in e.names}
    reduced: list[Entry] = []
    cases: list[Case] = []
    for entry in entries:
        keys = [_key(name_tokens(n, entry.kind)) for n in entry.names]
        eligible = [
            i
            for i in range(1, len(keys))
            if keys[i] and keys.count(keys[i]) == 1 and keys[i] not in keys[:i]
        ]
        if not eligible:
            reduced.append(entry)
            continue
        held = rng.choice(eligible)
        alias = entry.names[held]
        remaining = tuple(a for j, a in enumerate(entry.names[1:], 1) if j != held)
        reduced.append(replace(entry, aliases=remaining))
        letters = "".join(keys[held])
        others = [k for j, k in enumerate(keys) if j != held and k]
        similar = any(
            Indel.normalized_similarity(letters, "".join(k)) >= VARIANT_SIMILARITY
            for k in others
        )
        if any(same_name_spelled_differently(keys[held], k) for k in others):
            stratum = STRATA[0]
        else:
            stratum = STRATA[1] if similar else STRATA[2]
        cases.append(
            Case(
                alias,
                entry.kind,
                entry.id,
                split_of(entry.id),
                f"alias:{entry.kind}",
                stratum,
                similar,
            )
        )
    cases.extend(_negatives(entries, listed, rng))
    return reduced, cases


def _negatives(
    entries: Sequence[Entry], listed: set[tuple[str, ...]], rng: random.Random
) -> list[Case]:
    df: Counter[str] = Counter(
        t for e in entries for n in e.names for t in set(name_tokens(n, e.kind))
    )
    people = [
        name_tokens(e.name, e.kind)
        for e in entries
        if e.kind == "person" and len(name_tokens(e.name, e.kind)) >= 2
    ]
    others = [
        name_tokens(e.name, e.kind)
        for e in entries
        if e.kind != "person" and len(name_tokens(e.name, e.kind)) >= 2
    ]
    out: list[Case] = []
    for e in entries:
        tokens = name_tokens(e.name, e.kind)
        if len(tokens) < 2:
            continue
        if e.kind == "person":
            donor = rng.choice(people)
            made = (*tokens[:-1], donor[-1])
            family = "negative:surname-swap"
        else:
            donor = rng.choice(others)
            rarest = min(range(len(tokens)), key=lambda i: (df[tokens[i]], i))
            made = tuple(
                min(donor, key=lambda t: (df[t], t)) if i == rarest else t
                for i, t in enumerate(tokens)
            )
            family = "negative:word-swap"
        if _key(made) in listed:
            continue
        out.append(Case(" ".join(made), e.kind, None, split_of(e.id), family))
    return out


@dataclass(frozen=True, slots=True)
class Scored:
    case: Case
    true_score: float
    best_other: float
    top_is_true: bool


def score_cases(
    screener: Screener,
    cases: Iterable[Case],
    progress: Callable[[int], None] | None = None,
) -> list[Scored]:
    """Screen every case; keep the true entry's score and the best other score."""
    out = []
    for n, case in enumerate(cases, 1):
        hits = screener.screen(
            case.query, kind=case.kind, include_non_matches=True, limit=50
        )
        true = [h.score for h in hits if h.entry_id == case.truth]
        other = [h.score for h in hits if h.entry_id != case.truth]
        out.append(
            Scored(
                case,
                true[0] if true else 0.0,
                other[0] if other else 0.0,
                bool(hits) and hits[0].entry_id == case.truth,
            )
        )
        if progress is not None:
            progress(n)
    return out


def _rates(scored: Sequence[Scored], threshold: float) -> dict[str, float | int]:
    positives = [s for s in scored if s.case.truth is not None]
    negatives = [s for s in scored if s.case.truth is None]
    return {
        "threshold": threshold,
        "recall": _share(s.true_score >= threshold for s in positives),
        "review_rate": _share(s.best_other >= threshold for s in negatives),
        "positives": len(positives),
        "negatives": len(negatives),
    }


def _share(flags: Iterable[bool]) -> float:
    values = list(flags)
    return sum(values) / len(values) if values else 0.0


def threshold_for_review_rate(scored: Sequence[Scored], rate: float) -> float:
    """The lowest threshold whose review rate on ``scored`` negatives is <= ``rate``."""
    alerts = sorted(
        (s.best_other for s in scored if s.case.truth is None), reverse=True
    )
    allowed = int(rate * len(alerts))
    if allowed >= len(alerts):
        return 0.0
    # Strictly above the (allowed+1)-th highest negative score.
    return float(min(1.0, alerts[allowed] + 1e-9))


def threshold_for_recall(scored: Sequence[Scored], recall: float) -> float:
    """The highest threshold whose recall on ``scored`` positives is >= ``recall``."""
    found = sorted(
        (s.true_score for s in scored if s.case.truth is not None), reverse=True
    )
    if not found:
        return 0.0
    needed = max(1, min(len(found), int(-(-recall * len(found) // 1))))
    return float(found[needed - 1])


def report(
    scored: Sequence[Scored],
    *,
    match_threshold: float,
    review_threshold: float,
    review_rates: Sequence[float] = REVIEW_RATES,
) -> dict[str, Any]:
    """Recall at fixed review rates (thresholds from dev, measured on test), and at
    the given thresholds, per split and per case family."""
    dev = [s for s in scored if s.case.split == "dev"]
    test = [s for s in scored if s.case.split == "test"]
    at_rates: list[dict[str, Any]] = []
    for rate in review_rates:
        t = threshold_for_review_rate(dev, rate)
        at_rates.append(
            {"target_review_rate": rate, "dev": _rates(dev, t), "test": _rates(test, t)}
        )
    families = sorted({s.case.family for s in test if s.case.truth is not None})
    positives = [s for s in test if s.case.truth is not None]
    return {
        "at_review_rates": at_rates,
        "at_thresholds": {
            "match": {
                "dev": _rates(dev, match_threshold),
                "test": _rates(test, match_threshold),
            },
            "review": {
                "dev": _rates(dev, review_threshold),
                "test": _rates(test, review_threshold),
            },
        },
        "test_top1_accuracy": _share(s.top_is_true for s in positives),
        "test_positive_wrong_entry_at_match": _share(
            s.best_other >= match_threshold for s in positives
        ),
        "test_recall_at_review_by_stratum": {
            **{
                stratum: _rates(
                    [s for s in positives if s.case.stratum == stratum],
                    review_threshold,
                )["recall"]
                for stratum in STRATA
            },
            "similar-letters": _rates(
                [s for s in positives if s.case.similar_letters], review_threshold
            )["recall"],
        },
        "test_at_review_rates_by_kind_and_stratum": [
            _by_kind_and_stratum(positives, row) for row in at_rates
        ],
        "test_at_review_rates_spelling_variants": [
            {
                "target_review_rate": row["target_review_rate"],
                "recall": _rates(
                    [s for s in test if s.case.truth is None or s.case.variant],
                    row["dev"]["threshold"],
                )["recall"],
            }
            for row in at_rates
        ],
        "test_recall_at_review_by_family": {
            f: _rates([s for s in test if s.case.family == f], review_threshold)[
                "recall"
            ]
            for f in families
        },
        "cases": dict(Counter(f"{s.case.split}:{s.case.family}" for s in scored)),
    }


def _by_kind_and_stratum(
    positives: Sequence[Scored], row: dict[str, Any]
) -> dict[str, Any]:
    threshold = row["dev"]["threshold"]
    groups: dict[str, dict[str, list[Scored]]] = {}
    for s in positives:
        kind = s.case.kind or "unknown"
        groups.setdefault(kind, {}).setdefault(s.case.stratum, []).append(s)
    return {
        "target_review_rate": row["target_review_rate"],
        "threshold": threshold,
        "recall": {
            kind: {
                stratum: _share(s.true_score >= threshold for s in cases)
                for stratum, cases in sorted(strata.items())
            }
            for kind, strata in sorted(groups.items())
        },
        "positives": {
            kind: {stratum: len(cases) for stratum, cases in sorted(strata.items())}
            for kind, strata in sorted(groups.items())
        },
    }
