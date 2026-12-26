# SPDX-License-Identifier: MIT
"""Screen a name against watchlist entries: candidates, a score, three answers.

**Candidates.** Every listed name (primary and aliases) is indexed by five kinds of
key: each token's phonetic key, its coarse key (three letters or more), its first
three letters, the phonetic key of the whole name written as one word (so
*Abdalkarim* meets *Abd al Karim*), and the name's acronyms (and a one-word name as
an acronym, so *NIOC* meets *National Iranian Oil Co*). A query collects the names
sharing a key with it, weighting each key by how rare it is. Keys held by more than
``max_postings`` names are skipped while rarer keys exist, so a common given name
does not flood the candidates; when a query has only common keys they are used
anyway. At most ``max_candidates`` names, ranked by shared key weight and then by
closeness in token count, are ranked by
:func:`~joinless.engine.sanctions.names.quick_similarity`, and the best ``rerank``
of those are compared in full.

**Score.** Each shortlisted name is aligned with the query by
:func:`~joinless.engine.sanctions.names.compare`, with each token weighted by its
rarity in the list (a token in five names or fewer weighs 1, the most common weigh
0.2). The name score is the probability the fitted scorer
(:mod:`joinless.engine.sanctions.scorer`) gives that comparison, or, with
``model=None``, the alignment score itself; a name with exactly the query's tokens
scores 1. An entry scores its best name. Evidence then moves the score, and every
move is reported as a reason:

- date of birth: the same day +0.05; a year inside a listed range +0.02; every listed
  date two or more years away -0.10; one year away, no change;
- country (nationality, citizenship, place of birth, address): listed +0.02, not
  listed -0.03, only when the entry lists any country;
- entity kind (person, organization, vessel, aircraft): a different kind -0.15.

**Answers.** ``score >= match_threshold`` is ``match``; ``score >= review_threshold``
is ``unsure``, the review queue; below that, ``non-match``. Screening is tuned for
recall: a contradicting birth date or kind demotes a name match to review, it does not
dismiss it. The default thresholds are set on the development halves of the
synthetic alias evaluation (:mod:`joinless.engine.sanctions.evaluation`) of the OFAC
and UK lists: the lowest at which neither sends more than 0.5% of its hard negatives
to ``match`` (0.96), and more than 10% to review (0.38), rounded up; see
``docs/engine/sanctions.md``.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from joinless.engine.sanctions.names import (
    KINDS,
    acronyms,
    as_acronym,
    coarse_key,
    compare,
    name_tokens,
    phonetic_key,
    quick_similarity,
)
from joinless.engine.sanctions.scorer import MODEL, TreeModel, pair_features
from joinless.engine.sanctions.watchlist import (
    BirthDate,
    Entry,
    normalise_country,
    parse_birth_dates,
)
from joinless.engine.thresholds import Decision

MATCH_THRESHOLD = 0.96
REVIEW_THRESHOLD = 0.38

_DOB_DAY = 0.05
_DOB_YEAR = 0.02
_DOB_DIFFERS = -0.10
_COUNTRY_AGREES = 0.02
_COUNTRY_DIFFERS = -0.03
_KIND_DIFFERS = -0.15
_FULL_WEIGHT_DF = 5
_MIN_WEIGHT = 0.2


@dataclass(frozen=True, slots=True)
class Hit:
    """One watchlist entry a query may name."""

    entry_id: str
    source: str
    listed_name: str
    matched_name: str
    kind: str | None
    score: float
    name_score: float
    decision: Decision
    reasons: tuple[str, ...]
    programs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "source": self.source,
            "listed_name": self.listed_name,
            "matched_name": self.matched_name,
            "kind": self.kind,
            "score": round(self.score, 6),
            "name_score": round(self.name_score, 6),
            "decision": str(self.decision),
            "reasons": list(self.reasons),
            "programs": list(self.programs),
        }


def _keys(tokens: Sequence[str]) -> set[str]:
    keys = {"j:" + phonetic_key("".join(tokens))}
    keys.update("a:" + a for a in acronyms(tokens))
    if (short := as_acronym(tokens)) is not None:
        keys.add("a:" + short)
    for token in tokens:
        keys.add("x:" + token[:3])
        if key := phonetic_key(token):
            keys.add("p:" + key)
        if len(coarse := coarse_key(token)) >= 3:
            keys.add("c:" + coarse)
    return keys


class Screener:
    """An index over watchlist entries that screens one name at a time."""

    def __init__(
        self,
        entries: Sequence[Entry],
        *,
        match_threshold: float = MATCH_THRESHOLD,
        review_threshold: float = REVIEW_THRESHOLD,
        max_postings: int = 2000,
        max_candidates: int = 500,
        rerank: int = 100,
        model: TreeModel | None = MODEL,
    ) -> None:
        if not 0.0 <= review_threshold <= match_threshold:
            raise ValueError(
                "thresholds must satisfy 0 <= review_threshold <= match_threshold"
            )
        self.entries = list(entries)
        self.match_threshold = match_threshold
        self.review_threshold = review_threshold
        self.max_postings = max_postings
        self.max_candidates = max_candidates
        self.rerank = rerank
        self.model = model
        self._name_entry: list[int] = []
        self._name_text: list[str] = []
        self._name_tokens: list[tuple[str, ...]] = []
        self._postings: dict[str, list[int]] = defaultdict(list)
        df: Counter[str] = Counter()
        for e, entry in enumerate(self.entries):
            for name in entry.names:
                tokens = name_tokens(name, entry.kind)
                if not tokens:
                    continue
                index = len(self._name_tokens)
                self._name_entry.append(e)
                self._name_text.append(name)
                self._name_tokens.append(tokens)
                df.update(set(tokens))
                for key in _keys(tokens):
                    self._postings[key].append(index)
        n = max(len(self._name_tokens), 1)
        reference = max(math.log(n / _FULL_WEIGHT_DF), math.log(2))
        self._weights = {
            t: min(1.0, max(_MIN_WEIGHT, math.log(n / c) / reference))
            for t, c in df.items()
        }
        self._n = n

    def _weight(self, token: str) -> float:
        return self._weights.get(token, 1.0)

    def describe(self) -> dict[str, Any]:
        return {
            "entries": len(self.entries),
            "names": len(self._name_tokens),
            "sources": dict(Counter(e.source for e in self.entries)),
            "match_threshold": self.match_threshold,
            "review_threshold": self.review_threshold,
        }

    def _candidates(self, tokens: tuple[str, ...]) -> list[int]:
        keys = [k for k in _keys(tokens) if k in self._postings]
        rare = [k for k in keys if len(self._postings[k]) <= self.max_postings]
        shared: dict[int, float] = defaultdict(float)
        for key in rare or keys:
            postings = self._postings[key]
            weight = math.log(self._n / len(postings)) + 1.0
            for index in postings:
                shared[index] += weight
        return sorted(
            shared,
            key=lambda i: (-shared[i], abs(len(self._name_tokens[i]) - len(tokens))),
        )[: self.max_candidates]

    def _shortlist(self, tokens: tuple[str, ...]) -> list[int]:
        quick = sorted(
            (-quick_similarity(tokens, self._name_tokens[i], self._weight), i)
            for i in self._candidates(tokens)
        )
        return [i for _, i in quick[: self.rerank]]

    def _name_score(self, tokens: tuple[str, ...], index: int) -> tuple[float, float]:
        """The name score and the alignment score behind it."""
        listed = self._name_tokens[index]
        if sorted(tokens) == sorted(listed):
            return 1.0, 1.0
        comparison = compare(tokens, listed, self._weight)
        if self.model is None:
            return comparison.score, comparison.score
        kind = self.entries[self._name_entry[index]].kind
        return (
            self.model.probability(pair_features(comparison, kind)),
            comparison.score,
        )

    def screen(
        self,
        name: str,
        *,
        birth_date: str | None = None,
        country: str | None = None,
        kind: str | None = None,
        limit: int = 10,
        include_non_matches: bool = False,
    ) -> list[Hit]:
        """The entries ``name`` may be, best first (see the module docstring)."""
        if kind is not None and kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
        dates: tuple[BirthDate, ...] = ()
        if birth_date is not None:
            dates = parse_birth_dates(birth_date)
            if not dates:
                raise ValueError(f"cannot read the birth date {birth_date!r}")
        tokens = name_tokens(name, kind)
        if not tokens:
            raise ValueError("the name to screen has no letters or digits")
        best: dict[int, tuple[float, float, int]] = {}
        for index in self._shortlist(tokens):
            score, alignment = self._name_score(tokens, index)
            e = self._name_entry[index]
            if e not in best or score > best[e][0]:
                best[e] = (score, alignment, index)
        place = normalise_country(country) if country else None
        hits = [
            self._hit(e, s, a, i, dates, place, kind)
            for e, (s, a, i) in best.items()
            if s > 0
        ]
        hits.sort(key=lambda h: (-h.score, h.entry_id))
        if not include_non_matches:
            hits = [h for h in hits if h.decision is not Decision.NON_MATCH]
        return hits[:limit]

    def _hit(
        self,
        e: int,
        name_score: float,
        alignment: float,
        index: int,
        dates: tuple[BirthDate, ...],
        country: str | None,
        kind: str | None,
    ) -> Hit:
        entry = self.entries[e]
        matched = self._name_text[index]
        reasons = [
            (
                f"name score {name_score:.3f} (alignment {alignment:.3f}) "
                f"with listed name {matched!r}"
            )
        ]
        score = name_score
        if dates and entry.birth_dates:
            delta, reason = _date_evidence(dates[0], entry.birth_dates)
            score += delta
            if reason:
                reasons.append(reason)
        if country and entry.countries:
            if country in entry.countries:
                score += _COUNTRY_AGREES
                reasons.append(f"country agrees ({country})")
            else:
                score += _COUNTRY_DIFFERS
                reasons.append(
                    f"country differs (listed: {', '.join(sorted(entry.countries))})"
                )
        if kind and entry.kind and kind != entry.kind:
            score += _KIND_DIFFERS
            reasons.append(f"listed as {entry.kind}, not {kind}")
        score = min(1.0, max(0.0, score))
        if score >= self.match_threshold:
            decision = Decision.MATCH
            reasons.append(f"score >= match threshold {self.match_threshold}")
        elif score >= self.review_threshold:
            decision = Decision.UNSURE
            reasons.append(
                f"review threshold {self.review_threshold} <= score < "
                f"match threshold {self.match_threshold}"
            )
        else:
            decision = Decision.NON_MATCH
            reasons.append(f"score < review threshold {self.review_threshold}")
        return Hit(
            entry_id=entry.id,
            source=entry.source,
            listed_name=entry.name,
            matched_name=matched,
            kind=entry.kind,
            score=score,
            name_score=name_score,
            decision=decision,
            reasons=tuple(reasons),
            programs=entry.programs,
        )


def overall_decision(hits: Sequence[Hit]) -> Decision:
    """``match`` if any hit is a match, else ``unsure`` if any is, else ``non-match``."""
    decisions = {h.decision for h in hits}
    for decision in (Decision.MATCH, Decision.UNSURE):
        if decision in decisions:
            return decision
    return Decision.NON_MATCH


def _date_evidence(
    query: BirthDate, listed: Sequence[BirthDate]
) -> tuple[float, str | None]:
    if query.exact and any(d.exact == query.exact for d in listed):
        return _DOB_DAY, f"date of birth agrees ({query.exact})"
    if any(d.contains_year(query.year_from) for d in listed):
        return _DOB_YEAR, f"year of birth agrees ({query.year_from})"
    gap = min(
        min(abs(query.year_from - d.year_from), abs(query.year_from - d.year_to))
        for d in listed
    )
    if gap >= 2:
        shown = ", ".join(d.exact or f"{d.year_from}-{d.year_to}" for d in listed)
        return _DOB_DIFFERS, f"date of birth differs (listed: {shown})"
    return 0.0, None
