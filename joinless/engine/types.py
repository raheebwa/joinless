# SPDX-License-Identifier: MIT
"""The values that pass between the engine's stages (RFC-0006)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum


@dataclass(frozen=True, slots=True)
class Row:
    """One record: an identifier unique within its list, and its fields as text."""

    id: str
    fields: Mapping[str, str]


class Decision(StrEnum):
    """What the engine answers. ``UNSURE`` is an answer, not a failure."""

    MATCH = "match"
    UNSURE = "unsure"
    NO_MATCH = "no_match"


@dataclass(frozen=True, slots=True)
class ScoredPair:
    """Two identifiers and the calibrated probability that they name one entity."""

    left: str
    right: str
    probability: float


@dataclass(frozen=True, slots=True)
class Link:
    """One decided pair, with the reason and the evidence a reviewer needs."""

    left: str
    right: str
    probability: float
    decision: Decision
    reason: str
    evidence: Mapping[str, float] = field(default_factory=dict)
