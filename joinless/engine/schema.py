# SPDX-License-Identifier: MIT
"""Which fields are compared, and as what kind of value.

A field's kind selects its comparisons (see :mod:`joinless.engine.features`):

- ``name``: short names and titles;
- ``text``: long free text such as descriptions;
- ``code``: identifiers, model numbers, SKUs;
- ``number``: prices, years, quantities;
- ``date``: calendar days;
- ``categorical``: a small closed set of values, compared for equality.

:meth:`Schema.infer` picks kinds from the data, for fields present under the same name
on both sides. The rules, in order, over the non-missing values of both sides: at least
90% numeric → ``number``; at least 90% dates → ``date``; at least 80% single code-like
tokens → ``code``; ten or more words on average → ``text``; at most 100 distinct values,
each used at least twice on average and three words or fewer → ``categorical``;
otherwise ``name``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from joinless.engine.text import (
    extract_codes,
    is_missing,
    looks_numeric,
    normalize,
    parse_date,
)

KINDS = ("text", "name", "code", "number", "date", "categorical")
STRING_KINDS = frozenset({"text", "name", "code", "categorical"})

_NUMERIC_SHARE = 0.9
_DATE_SHARE = 0.9
_CODE_SHARE = 0.8
_TEXT_WORDS = 10
_CATEGORICAL_MAX_DISTINCT = 100
_CATEGORICAL_MAX_WORDS = 3
_SAMPLE = 2000

Record = Mapping[str, object]


@dataclass(frozen=True)
class FieldSpec:
    """One compared field; ``left`` and ``right`` name it on each side (default: name)."""

    name: str
    kind: str = "name"
    left: str = field(default="")
    right: str = field(default="")

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(
                f"field {self.name!r}: kind must be one of {KINDS}, not {self.kind!r}"
            )
        if not self.left:
            object.__setattr__(self, "left", self.name)
        if not self.right:
            object.__setattr__(self, "right", self.name)


class Schema:
    """An ordered list of :class:`FieldSpec`, unique by name."""

    def __init__(self, fields: Sequence[FieldSpec]) -> None:
        if not fields:
            raise ValueError("a schema needs at least one field")
        names = [f.name for f in fields]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate field names in {names}")
        self.fields: tuple[FieldSpec, ...] = tuple(fields)

    @classmethod
    def infer(cls, left: Sequence[Record], right: Sequence[Record]) -> Schema:
        """Fields named alike on both sides, each with a kind read from its values."""
        right_names = {k for r in right[:_SAMPLE] for k in r}
        ordered: dict[str, None] = {}
        for record in left[:_SAMPLE]:
            for key in record:
                if key != "id" and key in right_names:
                    ordered.setdefault(key)
        specs = []
        for name in ordered:
            values = [r.get(name) for side in (left, right) for r in side[:_SAMPLE]]
            specs.append(
                FieldSpec(
                    name, kind=_infer_kind([v for v in values if not is_missing(v)])
                )
            )
        return cls(specs)


def _share(values: Sequence[object], test: Callable[[object], bool]) -> float:
    return sum(1 for v in values if test(v)) / len(values)


def _single_code(value: object) -> bool:
    words = normalize(str(value)).split()
    return len(words) <= 2 and bool(extract_codes(str(value)))


def _infer_kind(values: Sequence[object]) -> str:
    if not values:
        return "name"
    if _share(values, looks_numeric) >= _NUMERIC_SHARE:
        return "number"
    if _share(values, lambda v: parse_date(v) is not None) >= _DATE_SHARE:
        return "date"
    if _share(values, _single_code) >= _CODE_SHARE:
        return "code"
    texts = [normalize(str(v)) for v in values]
    mean_words = sum(len(t.split()) for t in texts) / len(texts)
    if mean_words >= _TEXT_WORDS:
        return "text"
    distinct = len(set(texts))
    if (
        distinct <= _CATEGORICAL_MAX_DISTINCT
        and len(texts) >= 2 * distinct
        and mean_words <= _CATEGORICAL_MAX_WORDS
    ):
        return "categorical"
    return "name"
