# SPDX-License-Identifier: MIT
"""What two parties' facts say about each other, and how much each one counts."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from joinless.engine.sanctions.countries import country_code, country_name
from joinless.engine.sanctions.parties import (
    Birth,
    Kind,
    ListedParty,
    Party,
    parse_birth,
)


class Signals(NamedTuple):
    """What the model reads, each a number so that its weight can be read off."""

    asked_covered: float = 0.0
    listed_covered: float = 0.0
    clash: float = 0.0
    respelt: float = 0.0
    rarity: float = 0.0
    all_common: float = 0.0
    weak_name: float = 0.0
    birth_same: float = 0.0
    birth_year: float = 0.0
    birth_near: float = 0.0
    birth_differs: float = 0.0
    country_same: float = 0.0
    country_differs: float = 0.0
    form_differs: float = 0.0


def compare_facts(party: Party, listed: ListedParty, kind: Kind) -> Signals:
    """The signals that do not depend on the name."""
    # A ship changes flag as easily as name, so its flag says nothing either way.
    places = () if kind is Kind.VESSEL else party.countries
    countries = set(filter(None, map(country_code, places)))
    same, year, near, differs = compare_births(parse_birth(party.birth), listed.births)
    shared = bool(countries & set(listed.countries))
    return Signals(
        birth_same=same,
        birth_year=year,
        birth_near=near,
        birth_differs=differs,
        country_same=float(shared),
        country_differs=float(bool(countries and listed.countries) and not shared),
    )


def fact_evidence(party: Party, listed: ListedParty, signals: Signals) -> list[str]:
    births = " or ".join(map(str, listed.births))
    lines = [
        f"{verdict}: given {party.birth}, listed {births}"
        for flag, verdict in (
            (signals.birth_same, "date of birth agrees"),
            (signals.birth_year, "year of birth agrees"),
            (signals.birth_near, "birth is close but not equal"),
            (signals.birth_differs, "birth differs"),
        )
        if flag
    ]
    places = ", ".join(map(country_name, listed.countries))
    if signals.country_same:
        lines.append(f"country agrees: listed with {places}")
    if signals.country_differs:
        lines.append(
            f"country differs: given {', '.join(party.countries)}, listed {places}"
        )
    return lines


def compare_births(asked: Birth | None, listed: Sequence[Birth]) -> tuple[float, ...]:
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


def score(signals: Signals, kind: Kind) -> float:
    start, weights = _PERSON_WEIGHTS if kind is Kind.PERSON else _OTHER_WEIGHTS
    total = start + sum(a * b for a, b in zip(weights, signals, strict=True))
    return 1 / (1 + math.exp(-total))
