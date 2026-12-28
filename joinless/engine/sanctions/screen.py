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

from joinless.engine.sanctions import words as word_lists
from joinless.engine.sanctions.align import ALIKE, Aligned, align
from joinless.engine.sanctions.countries import country_code
from joinless.engine.sanctions.model import (
    Signals,
    compare_births,
    compare_facts,
    fact_evidence,
    score,
)
from joinless.engine.sanctions.names import (
    Token,
    is_common,
    is_stock_company,
    joined,
    letters_of,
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
    identifier_codes,
    parse_birth,
)
from joinless.engine.sanctions.request import refuse_unscreenable, unread
from joinless.engine.types import Decision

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


class _Alias(NamedTuple):
    party: int
    name: ListedName
    words: tuple[Token, ...]
    stock: bool | None


class _Asked(NamedTuple):
    """One name given, read once as each kind of party."""

    words: dict[Kind, tuple[Token, ...]]
    stock: bool | None


class _Compared(NamedTuple):
    """One name given, set against one listed name."""

    score: float
    alias: int
    aligned: Aligned
    signals: Signals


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
        self._spelt: dict[str, list[int]] = defaultdict(list)
        self._born: dict[_Day, list[int]] = defaultdict(list)
        self._names_of: list[range] = []
        counts: Counter[str] = Counter()
        vocabulary: dict[str, Token] = {}
        for number, party in enumerate(self._parties):
            seen: set[str] = set()
            for identifier in party.identifiers:
                self._identifiers[identifier].append(number)
            for day in {_day(birth) for birth in party.births if birth.day}:
                self._born[day].append(number)
            first = len(self._aliases)
            self._names_of.append(range(first, first + len(party.names)))
            for name in party.names:
                words = tokens(name.text, _name_kind(party.kind))
                alias = len(self._aliases)
                self._aliases.append(
                    _Alias(number, name, words, is_stock_company(name.text))
                )
                self._spelt[_spelling(name.text)].append(alias)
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
        self._weights = {
            word: self._rarity(word) for alias in self._aliases for word in alias.words
        }
        self._totals = [sum(map(self._weight, alias.words)) for alias in self._aliases]

    def screen(self, party: Party) -> list[Hit]:
        """Every entry worth a look, best first. An empty list means none was found.

        ``unread`` says what could not be compared, which an empty list does not show.
        """
        refuse_unscreenable(party)
        ignored = unread(party)
        closest = self._closest(party)
        judged = {
            number: self._judge(party, best, ignored)
            for number, best in closest.items()
        }
        found = {
            number: hit
            for number, hit in judged.items()
            if hit.decision is not Decision.NO_MATCH
            or _same_name(closest[number].signals)
        }
        if not parse_birth(party.birth):
            found = _hold_back_namesakes(found)
        for text in party.identifiers:
            for code in identifier_codes(text):
                for number in self._identifiers.get(code, ()):
                    found[number] = self._same_identifier(
                        party, number, text, judged.get(number), ignored
                    )
        # A held hit can score above an identifier match, which must still come first.
        return sorted(
            found.values(),
            key=lambda hit: (hit.decision is not Decision.MATCH, -hit.score),
        )

    def _judge(self, party: Party, best: _Compared, ignored: list[str]) -> Hit:
        score, alias, aligned, signals = best
        listed = self._parties[self._aliases[alias].party]
        decision = (
            Decision.MATCH
            if score >= _MATCH_FROM
            else Decision.UNSURE
            if score >= _UNSURE_FROM or _worth_a_look(signals, aligned)
            else Decision.NO_MATCH
        )
        held = _other_kind(party, listed) or _reason_to_hold(
            signals, aligned, listed.kind
        )
        evidence = [
            *self._name_evidence(best),
            *fact_evidence(party, listed, signals),
            *ignored,
        ]
        if decision is not Decision.NO_MATCH and held:
            decision = Decision.UNSURE
            evidence.append(f"{_HELD}{held}")
        return Hit(
            listed, score, decision, self._aliases[alias].name.text, tuple(evidence)
        )

    def _same_identifier(
        self,
        party: Party,
        number: int,
        text: str,
        by_name: Hit | None,
        ignored: list[str],
    ) -> Hit:
        """A shared number settles it when a telling part of the name agrees as well."""
        listed = self._parties[number]
        shared = f"the same identifier is listed: {text}"
        if by_name and by_name.decision is Decision.MATCH:
            return replace(by_name, score=0.99, evidence=(shared, *by_name.evidence))
        compared = [
            found
            for name in (party.name, *party.aliases)
            for asked in [_asked(name)]
            for alias in self._names_of[number]
            if (found := self._compare(party, asked, alias))
        ]
        telling = [found for found in compared if self._tells_apart(found)]
        best = max(telling or compared, default=None, key=lambda found: found.score)
        if best is None:
            name = listed.names[0].text
            evidence = [shared, "but no listed name resembles the name given"]
        else:
            name = self._aliases[best.alias].name.text
            evidence = [shared, *self._name_evidence(best)]
        signals = compare_facts(party, listed, listed.kind)
        evidence += [*fact_evidence(party, listed, signals), *ignored]
        held = [_other_kind(party, listed)]
        if signals.birth_differs or signals.country_differs:
            held.append("the number agrees but other facts differ")
        # A ship keeps its number when it changes its name.
        if not telling and not party.kind is listed.kind is Kind.VESSEL:
            held.append(
                "the names share only common words"
                if compared
                else "only the number agrees"
            )
        if any(held):
            evidence += [f"{_HELD}{reason}" for reason in held if reason]
            return Hit(listed, 0.6, Decision.UNSURE, name, tuple(evidence))
        return Hit(listed, 0.99, Decision.MATCH, name, tuple(evidence))

    def _tells_apart(self, found: _Compared) -> bool:
        """Whether the names agree in more than words that many parties have."""
        signals = found.signals
        return (
            _same_name(signals)
            or bool(signals.birth_same or signals.birth_year)
            or any(
                min(len(left.word), len(right.word)) > 1
                and not any(
                    self._is_common(word)
                    or word.text in _TRADE_WORDS
                    or country_code(word.word)
                    for word in (left, right)
                )
                for left, right, _ in found.aligned.pairs
            )
        )

    def _name_evidence(self, found: _Compared) -> list[str]:
        name = self._aliases[found.alias].name
        main = self._parties[self._aliases[found.alias].party].names[0].text
        note = "" if name.text == main else f', another name of "{main}"'
        lines = [f'name compared with "{name.text}"{note}']
        if name.weak:
            lines.append("the list itself marks that name as weak")
        lines += [
            f'"{left.word}" read as a spelling of "{right.word}"'
            for left, right, alike in found.aligned.pairs
            if alike < 1
        ]
        for words, where in (
            (found.aligned.only_asked, "in the name given but not in the listed one"),
            (found.aligned.only_listed, "in the listed name but not in the one given"),
        ):
            if words:
                lines.append(f"{where}: {' '.join(word.word for word in words)}")
        if found.signals.form_differs:
            lines.append("the legal form differs: only one of the two issues shares")
        return lines

    def _closest(self, party: Party) -> dict[int, _Compared]:
        """The best comparison for each listed party that could be the one asked about."""
        kinds = _BY_KIND if party.kind is Kind.UNKNOWN else (party.kind,)
        birth = parse_birth(party.birth)
        same_day = [
            alias
            for number in (self._born.get(_day(birth), ()) if birth else ())
            for alias in self._names_of[number]
        ]
        best: dict[int, _Compared] = {}
        for text in (party.name, *party.aliases):
            asked = _asked(text)
            options: list[tuple[int, Kind | None]] = [
                (alias, kind)
                for kind in kinds
                for alias in self._shortlist(asked.words[kind], kind)
            ]
            # The shortlist is the best few of one kind. A whole name, or two names and
            # the birth date, must be seen whatever else is on the lists.
            options += [
                (alias, None)
                for alias in (*self._spelt.get(_spelling(text), ()), *same_day)
            ]
            for alias, kind in options:
                found = self._compare(party, asked, alias, kind)
                if found is None or not (found.score > 0.02 or _notable(found)):
                    continue
                number = self._aliases[alias].party
                if number not in best or _rank(found) > _rank(best[number]):
                    best[number] = found
        return best

    def _compare(
        self, party: Party, asked: _Asked, alias: int, kind: Kind | None = None
    ) -> _Compared | None:
        """One name against one listed name, or None when they have no word in common."""
        listed = self._parties[self._aliases[alias].party]
        kind = kind or _name_kind(listed.kind)
        aligned = align(asked.words[kind], self._aliases[alias].words)
        if not aligned.pairs:
            return None
        signals = self._signals(aligned, asked.stock, alias, party, kind)
        return _Compared(score(signals, kind), alias, aligned, signals)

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
        # Words that were only asked about are not stored: that would grow without end.
        return self._weights.get(word) or self._rarity(word)

    def _rarity(self, word: Token) -> float:
        """How much a word narrows things down: the rarer, the more."""
        count = self._counts[_count_key(word)]
        if is_common(word):
            count = max(count, _COMMON_FLOOR)
        size = max(len(self._parties), 10_000)
        return max(math.log(size / (count + 1)), 0.5)

    def _is_common(self, word: Token) -> bool:
        return is_common(word) or self._counts[_count_key(word)] >= _COMMON_FROM

    def _signals(
        self,
        aligned: Aligned,
        stock: bool | None,
        alias: int,
        party: Party,
        kind: Kind,
    ) -> Signals:
        number, name, _, listed_stock = self._aliases[alias]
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
        return compare_facts(party, self._parties[number], kind)._replace(
            asked_covered=asked / asked_total,
            listed_covered=listed / listed_total,
            clash=min(spare_asked, spare_listed) / 10,
            respelt=1 - min(alike for _, _, alike in aligned.pairs),
            rarity=min(rarity, 25.0) / 10,
            all_common=float(common),
            weak_name=float(name.weak),
            form_differs=float(stock is not None and listed_stock is (not stock)),
        )


_Day = tuple[int, frozenset[int]]
_TRADE_WORDS = frozenset(
    word.text for word in tokens(word_lists.TRADE_WORDS, Kind.VESSEL)
)


def _day(birth: Birth) -> _Day:
    """A full birth date, whichever of its numbers is the month."""
    return birth.first_year, frozenset({birth.month, birth.day})


def _asked(name: str) -> _Asked:
    return _Asked(
        {kind: tokens(name, kind) for kind in _BY_KIND}, is_stock_company(name)
    )


def _spelling(name: str) -> str:
    """The words of a name in no order, to find the same name again."""
    return " ".join(sorted(letters_of(name)))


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


def _same_name(signals: Signals) -> bool:
    return min(signals.asked_covered, signals.listed_covered) >= 0.9


def _worth_a_look(signals: Signals, aligned: Aligned) -> bool:
    """Two coincidences no score should hide: a whole name, or two names and a birth date."""
    if signals.birth_same and len(aligned.pairs) >= 2:
        return True
    return _same_name(signals) and not signals.birth_differs


def _notable(found: _Compared) -> bool:
    return _same_name(found.signals) or _worth_a_look(found.signals, found.aligned)


def _rank(found: _Compared) -> tuple[bool, float]:
    """Best score first, but a name that must be shown before others that need not."""
    return found.score >= _UNSURE_FROM or _notable(found), found.score


def _other_kind(party: Party, listed: ListedParty) -> str:
    if Kind.UNKNOWN in (party.kind, listed.kind) or party.kind is listed.kind:
        return ""
    return f"listed as {listed.kind}, asked as {party.kind}"


def _reason_to_hold(signals: Signals, aligned: Aligned, kind: Kind) -> str:
    """Why a high score still goes to a reviewer, or empty when nothing holds it back."""
    if signals.birth_differs:
        return "the births do not agree"
    if signals.birth_same or signals.birth_year:
        if max(signals.asked_covered, signals.listed_covered) < 0.8:
            return "the birth agrees but only part of the name does"
        return ""
    if kind is Kind.VESSEL:
        return "many ships share a name, and no matching IMO number was given"
    if kind is Kind.PERSON and signals.all_common and not signals.country_same:
        return "this is a common name and nothing else confirms it"
    full_words = sum(
        min(len(left.word), len(right.word)) > 1 for left, right, _ in aligned.pairs
    )
    if kind is Kind.PERSON and full_words < 3:
        return "many people share two names, and no birth date confirms it"
    if signals.weak_name:
        return "only a name the list marks as weak agrees"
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
    if not any(compare_births(one[0], other)[3] for one in births for other in births):
        return found
    why = f"{_HELD}different listed people have this name, and no birth date was given"
    held = {
        number: replace(hit, decision=Decision.UNSURE, evidence=(*hit.evidence, why))
        for number, hit in people.items()
    }
    return found | held
