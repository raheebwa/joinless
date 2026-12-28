# SPDX-License-Identifier: MIT
"""Screens one party against the lists and says which entries it may be, and why.

This narrows down what a reviewer reads. It is not legal compliance advice, and a clean
answer does not mean that dealing with the party is lawful.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from heapq import nlargest
from itertools import pairwise
from typing import NamedTuple

from joinless.engine.sanctions.countries import country_code, country_name
from joinless.engine.sanctions.names import (
    Token,
    is_common,
    is_stock_company,
    joined,
    likeness,
    tokens,
    variant_groups,
)
from joinless.engine.sanctions.parties import (
    Birth,
    Kind,
    ListedName,
    ListedParty,
    Party,
    clean_identifier,
    parse_birth,
)
from joinless.engine.types import Decision

ALIKE = 0.75
_HELD = "held for review: "
_MATCH_FROM = 0.7
_UNSURE_FROM = 0.1
_COMMON_FROM = 25
_COMMON_FLOOR = 200
_SHORTLIST = 40
_NAMES_EACH = 3
_BY_KIND = (Kind.PERSON, Kind.ORGANISATION, Kind.VESSEL)


@dataclass(frozen=True, slots=True)
class Hit:
    """One list entry the party may be. ``score`` is a guide to order, not a promise.

    It was fitted on parties that are on several lists. Most customers are on none, so far
    fewer than 90 in 100 hits scored 0.9 will be true ones.
    """

    listed: ListedParty
    score: float
    decision: Decision
    name: str
    evidence: tuple[str, ...]


class Signals(NamedTuple):
    """What the model reads, each a number so that its weight can be read off."""

    asked_covered: float
    listed_covered: float
    clash: float
    respelt: float
    rarity: float
    all_common: float
    weak_name: float
    birth_same: float
    birth_year: float
    birth_near: float
    birth_differs: float
    country_same: float
    country_differs: float
    form_differs: float


class _Alias(NamedTuple):
    party: int
    name: ListedName
    words: tuple[Token, ...]
    stock: bool | None


class _Aligned(NamedTuple):
    pairs: list[tuple[Token, Token, float]]
    only_asked: list[Token]
    only_listed: list[Token]


class Screener:
    """An in-memory index over the listed parties. Build once, screen many."""

    def __init__(self, listed: Iterable[ListedParty]) -> None:
        self._parties = list(listed)
        if not self._parties:
            raise ValueError(
                "no listed parties: screening against nothing clears everybody"
            )
        self._aliases: list[_Alias] = []
        self._postings: dict[str, list[int]] = defaultdict(list)
        self._near: dict[str, list[Token]] = defaultdict(list)
        self._identifiers: dict[str, list[int]] = defaultdict(list)
        counts: Counter[str] = Counter()
        vocabulary: dict[str, Token] = {}
        for number, party in enumerate(self._parties):
            seen: set[str] = set()
            for identifier in party.identifiers:
                self._identifiers[identifier].append(number)
            for name in party.names:
                words = tokens(name.text, _name_kind(party.kind))
                alias = len(self._aliases)
                self._aliases.append(
                    _Alias(number, name, words, is_stock_company(name.text))
                )
                for word in {word.text: word for word in words}.values():
                    self._postings[word.text].append(alias)
                    vocabulary.setdefault(word.text, word)
                    seen.add(_count_key(word))
                for pair in pairwise(words):
                    self._postings["+" + joined(*pair).text].append(alias)
            counts.update(seen)
        for word in vocabulary.values():
            for key in _keys(word):
                self._near[key].append(word)
        self._counts = counts
        self._weights: dict[Token, float] = {}
        self._totals = [sum(map(self._weight, alias.words)) for alias in self._aliases]

    def screen(self, party: Party) -> list[Hit]:
        """Every entry worth a look, best first. An empty list means none was found."""
        closest = self._closest(party)
        judged = {
            number: self._judge(party, number, *best)
            for number, best in closest.items()
        }
        found = {
            number: hit
            for number, hit in judged.items()
            if hit.decision is not Decision.NO_MATCH or _same_name(closest[number][-1])
        }
        if not parse_birth(party.birth):
            found = _hold_back_namesakes(found)
        for text in party.identifiers:
            for number in self._identifiers.get(clean_identifier(text), ()):
                found[number] = self._same_identifier(
                    party, number, text, judged.get(number)
                )
        # A held hit can score above an identifier match, which must still come first.
        return sorted(
            found.values(),
            key=lambda hit: (hit.decision is not Decision.MATCH, -hit.score),
        )

    def _judge(
        self,
        party: Party,
        number: int,
        score: float,
        alias: int,
        aligned: _Aligned,
        signals: Signals,
    ) -> Hit:
        listed = self._parties[number]
        decision = (
            Decision.MATCH
            if score >= _MATCH_FROM
            else Decision.UNSURE
            if score >= _UNSURE_FROM or _worth_a_look(signals, aligned)
            else Decision.NO_MATCH
        )
        held = _reason_to_hold(signals, aligned, listed.kind)
        evidence = self._evidence(party, listed, alias, aligned, signals)
        if decision is not Decision.NO_MATCH and held:
            decision = Decision.UNSURE
            evidence.append(held)
        return Hit(
            listed, score, decision, self._aliases[alias].name.text, tuple(evidence)
        )

    def _same_identifier(
        self, party: Party, number: int, text: str, by_name: Hit | None
    ) -> Hit:
        """A shared number settles it, unless the names have nothing in common."""
        listed = self._parties[number]
        shared = f"the same identifier is listed: {text}"
        if listed.kind is not Kind.VESSEL and not _share_a_word(party, listed):
            unlike = (shared, "but no listed name resembles the name given")
            return Hit(listed, 0.6, Decision.UNSURE, listed.names[0].text, unlike)
        if by_name is None:
            known = (shared, "the rest of the name differs")
            return Hit(listed, 0.99, Decision.MATCH, listed.names[0].text, known)
        lines = [line for line in by_name.evidence if not line.startswith(_HELD)]
        return Hit(listed, 0.99, Decision.MATCH, by_name.name, (shared, *lines))

    def _evidence(
        self,
        party: Party,
        listed: ListedParty,
        alias: int,
        aligned: _Aligned,
        signals: Signals,
    ) -> list[str]:
        name = self._aliases[alias].name
        main = listed.names[0].text
        note = "" if name.text == main else f', another name of "{main}"'
        lines = [f'name compared with "{name.text}"{note}']
        if name.weak:
            lines.append("the list itself marks that name as weak")
        lines += [
            f'"{left.word}" read as a spelling of "{right.word}"'
            for left, right, alike in aligned.pairs
            if alike < 1
        ]
        for words, where in (
            (aligned.only_asked, "in the name given but not in the listed one"),
            (aligned.only_listed, "in the listed name but not in the one given"),
        ):
            if words:
                lines.append(f"{where}: {' '.join(word.word for word in words)}")
        births = " or ".join(map(str, listed.births))
        for flag, verdict in (
            (signals.birth_same, "date of birth agrees"),
            (signals.birth_year, "year of birth agrees"),
            (signals.birth_near, "birth is close but not equal"),
            (signals.birth_differs, "birth differs"),
        ):
            if flag:
                lines.append(f"{verdict}: given {party.birth}, listed {births}")
        if party.birth and not parse_birth(party.birth):
            lines.append(
                f'birth "{party.birth}" was not understood, so it was not compared'
            )
        lines += [
            f'country "{country}" was not recognised, so it was not compared'
            for country in party.countries
            if not country_code(country)
        ]
        places = ", ".join(map(country_name, listed.countries))
        if signals.country_same:
            lines.append(f"country agrees: listed with {places}")
        if signals.country_differs:
            lines.append(
                f"country differs: given {', '.join(party.countries)}, listed {places}"
            )
        return lines

    def _closest(self, party: Party) -> dict[int, tuple[float, int, _Aligned, Signals]]:
        birth = parse_birth(party.birth)
        countries = frozenset(filter(None, map(country_code, party.countries)))
        kinds = _BY_KIND if party.kind is Kind.UNKNOWN else (party.kind,)
        best: dict[int, tuple[float, int, _Aligned, Signals]] = {}
        for kind in kinds:
            # A ship changes flag as easily as name, so its flag says nothing either way.
            places = frozenset() if kind is Kind.VESSEL else countries
            for text in (party.name, *party.aliases):
                words, stock = tokens(text, kind), is_stock_company(text)
                for alias in self._shortlist(words, kind):
                    aligned = _align(words, self._aliases[alias].words)
                    signals = self._signals(aligned, stock, alias, birth, places)
                    score = _score(signals, kind)
                    number = self._aliases[alias].party
                    if score > best.get(number, (0.02,))[0]:
                        best[number] = (score, alias, aligned, signals)
        return best

    def _shortlist(self, words: Sequence[Token], kind: Kind) -> list[int]:
        """The listed names sharing the most identity with these words, few per party."""
        shared: dict[int, float] = defaultdict(float)
        for word in words:
            weight = self._weight(word)
            for near in self._neighbours(word):
                gain = weight * likeness(word, near)
                for alias in self._postings[near.text]:
                    shared[alias] += gain
            for alias in self._postings.get("+" + word.text, ()):
                shared[alias] += weight
        for pair in pairwise(words):
            weight = sum(map(self._weight, pair))
            for alias in self._postings.get(joined(*pair).text, ()):
                shared[alias] += weight
        total = sum(map(self._weight, words))
        ranked = nlargest(
            _SHORTLIST * 5,
            (
                (2 * gain / (total + self._totals[alias]), alias)
                for alias, gain in shared.items()
                if gain >= 0.5 * min(total, self._totals[alias])
                and self._parties[self._aliases[alias].party].kind
                in (kind, Kind.UNKNOWN)
            ),
        )
        taken: Counter[int] = Counter()
        chosen = []
        for _, alias in ranked:
            number = self._aliases[alias].party
            if taken[number] < _NAMES_EACH and (
                number in taken or len(taken) < _SHORTLIST
            ):
                taken[number] += 1
                chosen.append(alias)
        return chosen

    def _neighbours(self, word: Token) -> list[Token]:
        near = {
            other.text: other
            for key in _keys(word)
            for other in self._near.get(key, ())
        }
        return [other for other in near.values() if likeness(word, other) >= ALIKE]

    def _weight(self, word: Token) -> float:
        """How much a word narrows things down: the rarer, the more."""
        if word not in self._weights:
            count = self._counts[_count_key(word)]
            if is_common(word):
                count = max(count, _COMMON_FLOOR)
            size = max(len(self._parties), 10_000)
            self._weights[word] = max(math.log(size / (count + 1)), 0.5)
        return self._weights[word]

    def _is_common(self, word: Token) -> bool:
        return is_common(word) or self._counts[_count_key(word)] >= _COMMON_FROM

    def _signals(
        self,
        aligned: _Aligned,
        stock: bool | None,
        alias: int,
        birth: Birth | None,
        countries: frozenset[str],
    ) -> Signals:
        number, name, _, listed_stock = self._aliases[alias]
        party = self._parties[number]
        asked = listed = rarity = 0.0
        common = True
        for left, right, alike in aligned.pairs:
            initial = min(len(left.word), len(right.word)) == 1
            weight = min(self._weight(left), self._weight(right)) * (
                0.2 if initial else 1.0
            )
            asked += alike * self._weight(left)
            listed += alike * self._weight(right)
            rarity += alike * weight
            common = common and (
                initial or self._is_common(left) or self._is_common(right)
            )
        spare_asked = sum(map(self._weight, aligned.only_asked))
        spare_listed = sum(map(self._weight, aligned.only_listed))
        asked_total = (
            sum(self._weight(left) for left, _, _ in aligned.pairs) + spare_asked
        )
        listed_total = (
            sum(self._weight(right) for _, right, _ in aligned.pairs) + spare_listed
        )
        same, year, near, differs = _compare_births(birth, party.births)
        shared = bool(countries & set(party.countries))
        return Signals(
            asked_covered=asked / asked_total,
            listed_covered=listed / listed_total,
            clash=min(spare_asked, spare_listed) / 10,
            respelt=1 - min(alike for _, _, alike in aligned.pairs),
            rarity=min(rarity, 25.0) / 10,
            all_common=float(common),
            weak_name=float(name.weak),
            birth_same=same,
            birth_year=year,
            birth_near=near,
            birth_differs=differs,
            country_same=float(shared),
            country_differs=float(bool(countries and party.countries) and not shared),
            form_differs=float(stock is not None and listed_stock is (not stock)),
        )


def _name_kind(kind: Kind) -> Kind:
    return kind if kind in _BY_KIND else Kind.VESSEL


def _count_key(word: Token) -> str:
    return word.bones if len(word.bones) >= 4 else word.text


def _keys(word: Token) -> set[str]:
    """Index keys: two words within one slip of each other share at least one."""
    keys = {f"b{word.bones}"}
    if len(word.bones) >= 4:
        keys |= {f"b{part}" for part in _shortened(word.bones)}
    if not word.bare:
        keys.add(f"t{word.text}")
        keys |= {f"g{group}" for group in variant_groups(word)}
        if len(word.text) >= 4:
            keys |= {f"t{part}" for part in _shortened(word.text)}
    return keys


def _shortened(text: str) -> set[str]:
    return {text[:at] + text[at + 1 :] for at in range(len(text))}


def _align(asked: Sequence[Token], listed: Sequence[Token]) -> _Aligned:
    """Pairs up words whatever their order, best pairs first, then respaced ones."""
    options = sorted(
        (
            (likeness(left, right), i, j)
            for i, left in enumerate(asked)
            for j, right in enumerate(listed)
        ),
        key=lambda option: (-option[0], option[1], option[2]),
    )
    pairs = []
    left_over, right_over = dict(enumerate(asked)), dict(enumerate(listed))
    for alike, i, j in options:
        if alike < ALIKE:
            break
        if i in left_over and j in right_over:
            pairs.append((left_over.pop(i), right_over.pop(j), alike))
    pairs += _respaced(left_over, right_over)
    pairs += [(a, b, alike) for b, a, alike in _respaced(right_over, left_over)]
    return _Aligned(pairs, list(left_over.values()), list(right_over.values()))


def _respaced(
    whole: dict[int, Token], parts: dict[int, Token]
) -> list[tuple[Token, Token, float]]:
    found = []
    for i, word in list(whole.items()):
        for j in list(parts):
            if j + 1 in parts:
                together = joined(parts[j], parts[j + 1])
                if (alike := likeness(word, together)) >= 0.9:
                    del whole[i], parts[j], parts[j + 1]
                    found.append((word, together, alike))
                    break
    return found


def _compare_births(asked: Birth | None, listed: Sequence[Birth]) -> tuple[float, ...]:
    """Same day, same year, near miss, different: at most one is 1. All 0 means unknown."""
    if asked is None or not listed:
        return 0.0, 0.0, 0.0, 0.0
    best = min(_birth_gap(asked, birth) for birth in listed)
    return tuple(float(best == level) for level in range(4))


def _birth_gap(asked: Birth, listed: Birth) -> int:
    apart = max(
        asked.first_year - listed.last_year, listed.first_year - asked.last_year
    )
    both_dated = bool(asked.day and listed.day)
    if both_dated and {asked.month, asked.day} == {listed.month, listed.day}:
        return 0 if apart <= 0 else 2 if apart <= 10 else 3
    if apart <= 0:
        return 2 if both_dated else 1
    return 2 if apart == 1 else 3


# Fitted by logistic regression on parties found on two official lists. The birth weights
# are set from how often each outcome occurs, because equal births helped find those pairs.
_PERSON_WEIGHTS = (
    -25.0,
    Signals(
        asked_covered=13.1,
        listed_covered=11.0,
        clash=-5.0,
        respelt=-4.2,
        rarity=2.6,
        all_common=-1.4,
        weak_name=-0.7,
        birth_same=7.0,
        birth_year=2.1,
        birth_near=0.0,
        birth_differs=-5.0,
        country_same=0.5,
        country_differs=-2.6,
        form_differs=0.0,
    ),
)
_OTHER_WEIGHTS = (
    -12.5,
    Signals(
        asked_covered=6.0,
        listed_covered=6.9,
        clash=-0.4,
        respelt=-0.3,
        rarity=1.6,
        all_common=-2.5,
        weak_name=-1.6,
        birth_same=0.0,
        birth_year=0.0,
        birth_near=0.0,
        birth_differs=0.0,
        country_same=0.4,
        country_differs=-1.8,
        form_differs=-5.9,
    ),
)


def _score(signals: Signals, kind: Kind) -> float:
    start, weights = _PERSON_WEIGHTS if kind is Kind.PERSON else _OTHER_WEIGHTS
    total = start + sum(a * b for a, b in zip(weights, signals, strict=True))
    return 1 / (1 + math.exp(-total))


def _share_a_word(party: Party, listed: ListedParty) -> bool:
    kind = _name_kind(listed.kind)
    asked = [
        word for name in (party.name, *party.aliases) for word in tokens(name, kind)
    ]
    names = [word for name in listed.names for word in tokens(name.text, kind)]
    return any(
        len(left.word) > 1 and likeness(left, right) >= ALIKE
        for left in asked
        for right in names
    )


def _same_name(signals: Signals) -> bool:
    return min(signals.asked_covered, signals.listed_covered) >= 0.9


def _worth_a_look(signals: Signals, aligned: _Aligned) -> bool:
    """Two coincidences no score should hide: a whole name, or two names and a birth date."""
    if signals.birth_same:
        return len(aligned.pairs) >= 2
    return _same_name(signals) and not signals.birth_differs


def _reason_to_hold(signals: Signals, aligned: _Aligned, kind: Kind) -> str:
    """Why a high score still goes to a reviewer, or empty when nothing holds it back."""
    if signals.birth_differs:
        return f"{_HELD}the births do not agree"
    if signals.birth_same or signals.birth_year:
        if max(signals.asked_covered, signals.listed_covered) < 0.8:
            return f"{_HELD}the birth agrees but only part of the name does"
        return ""
    if kind is Kind.VESSEL:
        return f"{_HELD}many ships share a name, and no matching IMO number was given"
    if kind is Kind.PERSON and signals.all_common and not signals.country_same:
        return f"{_HELD}this is a common name and nothing else confirms it"
    full_words = sum(
        min(len(left.word), len(right.word)) > 1 for left, right, _ in aligned.pairs
    )
    if kind is Kind.PERSON and full_words < 3:
        return f"{_HELD}many people share two names, and no birth date confirms it"
    if signals.weak_name:
        return f"{_HELD}only a name the list marks as weak agrees"
    return ""


def _hold_back_namesakes(found: dict[int, Hit]) -> dict[int, Hit]:
    """Without a birth date, one name on several different people picks none of them."""
    people = {
        number: hit
        for number, hit in found.items()
        if hit.decision is Decision.MATCH
        and hit.listed.kind is Kind.PERSON
        and hit.listed.births
    }
    births = [hit.listed.births for hit in people.values()]
    if not any(_compare_births(one[0], other)[3] for one in births for other in births):
        return found
    why = f"{_HELD}different listed people have this name, and no birth date was given"
    held = {
        number: replace(hit, decision=Decision.UNSURE, evidence=(*hit.evidence, why))
        for number, hit in people.items()
    }
    return found | held
