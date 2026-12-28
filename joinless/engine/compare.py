# SPDX-License-Identifier: MIT
"""Turn two rows into evidence: a fixed-order vector of named numbers (RFC-0006).

Two kinds. *General* evidence means the same thing on any schema, so a model fitted on it
alone can be tried on lists it has never seen. *Field* evidence describes one mapped column
and only makes sense for that schema. A comparison that cannot be made is NaN, never 0:
"no price given" and "the same price" must stay different (ADR-0013).

To add evidence, write one function under ``@_general(...)`` that returns one number per
name. Nothing else needs to change.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

from joinless.engine.types import Row

Floats = NDArray[np.float32]
Ints = NDArray[np.int64]
Vector = Mapping[str, float]

NAN = math.nan

# Longer values are judged on their first part. What identifies a record is rarely past this
# point, and one cell holding a whole document must not stall the run.
_TEXT_LIMIT = 2000
_PARTIAL_LIMIT = 300
_TOKEN_LIMIT = 40

_TOKEN = re.compile(r"[^\W_]+(?:\.\d+)*")
_PIECE = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")
_WORD = re.compile(r"[^\W_]+(?:[.\-/][^\W_]+)*")
_DIGIT = re.compile(r"\d")
_LETTER = re.compile(r"[^\W\d_]")
_SQUEEZE = re.compile(r"[\W_]+")

# Unit spellings, each as (dimension, multiplier), so that 1 tb and 1000 gb agree.
_UNITS: dict[str, tuple[str, float]] = {
    **dict.fromkeys(("gb", "gig", "gigabyte"), ("bytes", 1e9)),
    "tb": ("bytes", 1e12),
    "mb": ("bytes", 1e6),
    **dict.fromkeys(("inch", "inches", "in", '"', "''"), ("inch", 1.0)),
    "ft": ("inch", 12.0),
    "mm": ("mm", 1.0),
    "cm": ("mm", 10.0),
    "m": ("mm", 1000.0),
    **dict.fromkeys(("w", "watt", "watts"), ("watt", 1.0)),
    "kw": ("watt", 1000.0),
    "mhz": ("mhz", 1.0),
    "ghz": ("mhz", 1000.0),
    **dict.fromkeys(("mp", "megapixel"), ("megapixel", 1.0)),
    "mah": ("mah", 1.0),
    "ml": ("litre", 0.001),
    "cl": ("litre", 0.01),
    "l": ("litre", 1.0),
    "oz": ("ounce", 1.0),
    "lb": ("ounce", 16.0),
    "g": ("gram", 1.0),
    "kg": ("gram", 1000.0),
    "v": ("volt", 1.0),
    **dict.fromkeys(("pk", "pack"), ("pack", 1.0)),
    "port": ("port", 1.0),
    **dict.fromkeys(("user", "users"), ("user", 1.0)),
    "x": ("times", 1.0),
}
_QUANTITY = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*-?\s*("
    + "|".join(sorted(map(re.escape, _UNITS), key=len, reverse=True))
    + r")(?![^\W_])"
)

_CURRENCY = re.compile(r"\s|[$€£¥]|\b[A-Za-z]{3}\b")
_ISO_DATE = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
_LOCAL_DATE = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})")
_YEAR = re.compile(r"(?<!\d)(1\d{3}|20\d{2})(?!\d)")


class Role(StrEnum):
    """What a column holds, which decides how its values are compared."""

    TITLE = "title"
    CODE = "code"
    NUMBER = "number"
    MONEY = "money"
    DATE = "date"
    TEXT = "text"


_WORDED = frozenset({Role.TITLE, Role.CODE, Role.TEXT})
_MEASURED = (Role.MONEY, Role.NUMBER, Role.DATE)


@dataclass(frozen=True, slots=True)
class Field:
    """One column, under the name each list gives it. ``None`` where a list lacks it."""

    left: str | None
    right: str | None
    role: Role

    @property
    def name(self) -> str:
        return self.left if self.left is not None else str(self.right)


@dataclass(frozen=True, slots=True)
class Schema:
    """The columns of two lists, paired and given roles.

    With ``one_list`` both sides of a pair come from the same list, so an identifier means
    the same record on either side.
    """

    fields: tuple[Field, ...]
    one_list: bool = False

    def __post_init__(self) -> None:
        if self.one_list and any(f.left != f.right for f in self.fields):
            raise ValueError("a column of one list has one name, on either side")
        if not any(f.role is Role.TITLE for f in self.paired):
            raise ValueError("a schema needs a title column that both lists have")

    @property
    def paired(self) -> tuple[Field, ...]:
        return tuple(
            f for f in self.fields if f.left is not None and f.right is not None
        )


def normalise(value: str) -> str:
    """Lower case without accents, cut to length. Scripts other than Latin survive."""
    value = value[:_TEXT_LIMIT]
    if value.isascii():
        return value.lower()
    folded = unicodedata.normalize("NFKD", value).casefold()
    return "".join(c for c in folded if not unicodedata.combining(c))


def tokens(value: str) -> list[str]:
    return _TOKEN.findall(value)


def codes(value: str) -> set[str]:
    """Tokens that look like a part number, phone or registration number, unpunctuated."""
    found = set()
    for word in _WORD.findall(value):
        if len(word) >= 4 and _DIGIT.search(word):
            code = _SQUEEZE.sub("", word)
            if len(code) >= 5 or (len(code) == 4 and _LETTER.search(code)):
                found.add(code)
    return found


def quantities(value: str) -> dict[str, set[float]]:
    found: dict[str, set[float]] = {}
    for amount, unit in _QUANTITY.findall(value):
        dimension, scale = _UNITS[unit]
        found.setdefault(dimension, set()).add(
            round(float(amount.replace(",", ".")) * scale, 4)
        )
    return found


def number(value: str) -> float:
    """The number a cell holds, or NaN. A comma is a decimal point only if it must be."""
    digits = _CURRENCY.sub("", value)
    if re.search(r",\d{1,2}$", digits):
        digits = digits.replace(".", "").replace(",", ".")
    try:
        parsed = float(digits.replace(",", ""))
    except ValueError:
        return NAN
    return parsed if math.isfinite(parsed) else NAN


Day = tuple[int, int | None, int | None]
Value = str | float | Day | None


def day(value: str) -> Day | None:
    """Year, month, day; the last two are None when absent or when their order is unclear."""
    if found := _ISO_DATE.search(value):
        year, month, day_ = map(int, found.groups())
    elif found := _LOCAL_DATE.search(value):
        first, second, year = map(int, found.groups())
        if first <= 12 and second <= 12 and first != second:
            return year, None, None
        month, day_ = (
            sorted((first, second)) if max(first, second) > 12 else (first, second)
        )
    elif found := _YEAR.search(value):
        return int(found[1]), None, None
    else:
        return None
    try:
        date(year, month, day_)
    except ValueError:
        return None
    return year, month, day_


def _years_apart(a: Day, b: Day) -> float:
    if a[1] is None or a[2] is None or b[1] is None or b[2] is None:
        return float(a[0] - b[0])
    return (date(a[0], a[1], a[2]) - date(b[0], b[1], b[2])).days / 365.25


@lru_cache(maxsize=1 << 16)
def _word_grams(word: str) -> tuple[str, ...]:
    """Three- and four-character runs of one word, padded so that its ends count."""
    padded = f" {word} "
    return tuple(
        padded[i : i + size]
        for size in (3, 4)
        for i in range(max(len(padded) - size + 1, 1))
    )


def _grams(value: str) -> list[str]:
    return [gram for word in value.split() for gram in _word_grams(word)]


class Statistics:
    """How rare each word and character run is across both lists."""

    def __init__(self, records: Iterable[str]) -> None:
        self._size = 0
        self._words: Counter[str] = Counter()
        grams: Counter[str] = Counter()
        for text in records:
            self._size += 1
            self._words.update(set(tokens(text)))
            grams.update(set(_grams(text)))
        self._rarest = math.log((self._size + 1) / 0.5)
        # A run seen once can never be shared by two records, so it is not kept.
        self._grams = {g: self._smooth(n) for g, n in grams.items() if n > 1}

    def _smooth(self, count: int) -> float:
        return math.log((1 + self._size) / (1 + count)) + 1

    def weight(self, word: str) -> float:
        """Near 0 for a word in every record, 1 for one never seen, at any list size."""
        return math.log((self._size + 1) / (self._words[word] + 0.5)) / self._rarest

    def words(self, found: Iterable[str]) -> Vector:
        return _unit(
            {
                w: _damp(n) * self._smooth(self._words[w])
                for w, n in Counter(found).items()
            }
        )

    def grams(self, text: str) -> Vector:
        rare = self._grams
        return _unit(
            {
                g: _damp(n) * rare[g]
                for g, n in Counter(_grams(text)).items()
                if g in rare
            }
        )


def _damp(count: int) -> float:
    return 1 + math.log(count) if count > 1 else 1.0


def _unit(vector: dict[str, float]) -> Vector:
    length = math.sqrt(sum(v * v for v in vector.values()))
    return {k: v / length for k, v in vector.items()}


def _cosine(a: Vector, b: Vector) -> float:
    if not a or not b:
        return NAN
    return sum(a[k] * b[k] for k in a.keys() & b.keys())


class Profile:
    """Everything about one row that does not depend on what it is compared with."""

    __slots__ = (
        "codes",
        "columns",
        "numbers",
        "ordered",
        "quantities",
        "record_grams",
        "record_words",
        "squeezed",
        "title",
        "title_codes",
        "title_grams",
        "title_words",
        "values",
        "weights",
    )

    def __init__(
        self,
        values: Sequence[Value],
        columns: Mapping[Role, Sequence[Value]],
        record: str,
        seen: Statistics,
    ) -> None:
        self.values = values
        self.columns = columns
        self.title = title = _joined(columns[Role.TITLE])
        self.ordered = tokens(title)
        self.weights = {w: seen.weight(w) for w in self.ordered}
        self.numbers = [p for p in _PIECE.findall(title) if p[0].isdigit()]
        self.codes = codes(record) | codes(
            " ".join(_SQUEEZE.sub("", str(v)) for v in columns[Role.CODE])
        )
        self.title_codes = codes(title)
        self.squeezed = _SQUEEZE.sub("", record)
        self.quantities = quantities(title)
        self.record_words = seen.words(tokens(record))
        self.record_grams = seen.grams(record)
        self.title_words = seen.words(self.ordered)
        self.title_grams = seen.grams(title)


def _joined(values: Iterable[Value]) -> str:
    return " ".join(str(v) for v in values if v)


Measure = Callable[[Profile, Profile], tuple[float, ...]]
_GENERAL: list[tuple[tuple[str, ...], Measure]] = []


def _general(*names: str) -> Callable[[Measure], Measure]:
    def register(measure: Measure) -> Measure:
        _GENERAL.append((names, measure))
        return measure

    return register


@_general(
    "record: shared words",
    "record: shared character runs",
    "title: shared words",
    "title: shared character runs",
)
def _cosines(a: Profile, b: Profile) -> tuple[float, ...]:
    return (
        _cosine(a.record_words, b.record_words),
        _cosine(a.record_grams, b.record_grams),
        _cosine(a.title_words, b.title_words),
        _cosine(a.title_grams, b.title_grams),
    )


@_general(
    "title: weight shared",
    "title: weight only on the left",
    "title: weight only on the right",
    "title: part of the left explained",
    "title: part of the right explained",
    "title: overlap both ways",
    "title: strongest shared word",
    "title: strongest word missing on the right",
    "title: strongest word missing on the left",
    "title: words only on the left",
    "title: words only on the right",
    "title: same first word",
)
def _overlap(a: Profile, b: Profile) -> tuple[float, ...]:
    if not a.ordered or not b.ordered:
        return (NAN,) * 12
    shared = [w for word, w in a.weights.items() if word in b.weights]
    left, right = _unexplained(a, b), _unexplained(b, a)
    both, only_left, only_right = sum(shared), sum(left), sum(right)
    return (
        both,
        only_left,
        only_right,
        _share(both, only_left),
        _share(both, only_right),
        _share(both, only_left + only_right),
        max(shared, default=0.0),
        max(left, default=0.0),
        max(right, default=0.0),
        len(left),
        len(right),
        a.ordered[0] == b.ordered[0],
    )


def _unexplained(a: Profile, b: Profile) -> list[float]:
    """Weights of words the other record lacks, forgiving ones it only spaces differently."""
    return [
        weight
        for word, weight in a.weights.items()
        if word not in b.weights and not (len(word) > 3 and word in b.squeezed)
    ]


def _share(part: float, rest: float) -> float:
    return part / (part + rest) if part + rest else 0.0


@_general(
    "title: left explained allowing typos", "title: right explained allowing typos"
)
def _typos(a: Profile, b: Profile) -> tuple[float, ...]:
    left, right = list(a.weights)[:_TOKEN_LIMIT], list(b.weights)[:_TOKEN_LIMIT]
    if not left or not right:
        return NAN, NAN
    near = process.cdist(left, right, scorer=JaroWinkler.similarity, score_cutoff=0.85)
    return (
        _weighted(near.max(axis=1), [a.weights[w] for w in left]),
        _weighted(near.max(axis=0), [b.weights[w] for w in right]),
    )


def _weighted(scores: NDArray[Any], weights: list[float]) -> float:
    total = sum(weights)
    return float(scores @ weights) / total if total else 0.0


@_general(
    "title: same words in any order",
    "title: same words sorted",
    "title: one inside the other",
    "title: same start",
    "title: same spelling",
    "title: length ratio",
    "title: left length",
    "title: right length",
)
def _spelling(a: Profile, b: Profile) -> tuple[float, ...]:
    if not a.title or not b.title:
        return (NAN,) * 8
    lengths = len(a.title), len(b.title)
    return (*_similarities(a.title, b.title), lengths[0] / lengths[1], *lengths)


def _similarities(x: str, y: str) -> tuple[float, float, float, float, float]:
    return (
        fuzz.token_set_ratio(x, y),
        fuzz.token_sort_ratio(x, y),
        fuzz.partial_ratio(x[:_PARTIAL_LIMIT], y[:_PARTIAL_LIMIT]),
        100 * JaroWinkler.similarity(x, y),
        fuzz.ratio(x, y),
    )


@_general(
    "numbers: shared",
    "numbers: only on the left",
    "numbers: only on the right",
    "numbers: overlap",
    "numbers: same first",
)
def _numbers(a: Profile, b: Profile) -> tuple[float, ...]:
    if not a.numbers or not b.numbers:
        return NAN, len(set(a.numbers)), len(set(b.numbers)), NAN, NAN
    left, right = set(a.numbers), set(b.numbers)
    shared = len(left & right)
    return (
        shared,
        len(left - right),
        len(right - left),
        shared / len(left | right),
        a.numbers[0] == b.numbers[0],
    )


@_general(
    "codes: shared",
    "codes: left ones found on the right",
    "codes: right ones found on the left",
    "codes: left ones missing on the right",
    "codes: right ones missing on the left",
    "codes: longest left one found",
    "codes: longest right one found",
    "codes: closest spelling",
)
def _codes(a: Profile, b: Profile) -> tuple[float, ...]:
    left = [code in b.squeezed for code in a.title_codes]
    right = [code in a.squeezed for code in b.title_codes]
    return (
        len(a.codes & b.codes) if a.codes and b.codes else NAN,
        sum(left) if left else NAN,
        sum(right) if right else NAN,
        len(left) - sum(left) if left else NAN,
        len(right) - sum(right) if right else NAN,
        max((len(c) for c in a.codes if c in b.squeezed), default=0)
        if a.codes
        else NAN,
        max((len(c) for c in b.codes if c in a.squeezed), default=0)
        if b.codes
        else NAN,
        max(
            (
                Levenshtein.normalized_similarity(x, y)
                for x in a.title_codes
                for y in b.title_codes
            ),
            default=NAN,
        ),
    )


@_general("quantities: agreeing", "quantities: conflicting")
def _quantities(a: Profile, b: Profile) -> tuple[float, ...]:
    common = a.quantities.keys() & b.quantities.keys()
    if not common:
        return NAN, NAN
    agreeing = sum(not a.quantities[d].isdisjoint(b.quantities[d]) for d in common)
    return agreeing, len(common) - agreeing


@_general(
    "money: relative gap",
    "money: ratio, log",
    "number: relative gap",
    "number: ratio, log",
    "date: years apart",
    "date: years later on the left",
)
def _measured(a: Profile, b: Profile) -> tuple[float, ...]:
    return tuple(
        value
        for role in _MEASURED
        for value in min(
            (_gap(x, y) for x, y in zip(a.columns[role], b.columns[role], strict=True)),
            key=lambda gap: math.inf if math.isnan(gap[0]) else gap[0],
            default=(NAN, NAN),
        )
    )


def _gap(x: Value, y: Value) -> tuple[float, float]:
    if isinstance(x, tuple) and isinstance(y, tuple):
        years = _years_apart(x, y)
        return abs(years), years
    if not isinstance(x, float) or not isinstance(y, float) or math.isnan(x + y):
        return NAN, NAN
    relative = abs(x - y) / max(abs(x), abs(y)) if x != y else 0.0
    return relative, math.log(x / y) if x > 0 and y > 0 else NAN


@_general("text: best field", "text: average field", "text: worst field")
def _texts(a: Profile, b: Profile) -> tuple[float, ...]:
    alike = _alike(a, b, Role.TEXT, fuzz.token_set_ratio)
    return (max(alike), sum(alike) / len(alike), min(alike)) if alike else (NAN,) * 3


@_general("code: best field")
def _code_fields(a: Profile, b: Profile) -> tuple[float, ...]:
    return (max(_alike(a, b, Role.CODE, fuzz.ratio), default=NAN),)


def _alike(
    a: Profile, b: Profile, role: Role, scorer: Callable[..., float]
) -> list[float]:
    pairs = zip(a.columns[role], b.columns[role], strict=True)
    return [scorer(x, y) for x, y in pairs if x and y]


GENERAL: tuple[str, ...] = tuple(name for names, _ in _GENERAL for name in names)

_FIELD_WORDED = (
    "blank sides",
    "same words in any order",
    "same words sorted",
    "one inside the other",
    "same start",
    "same spelling",
    "words in common",
)
_FIELD_MEASURED = ("relative gap", "ratio, log")
_FIELD_DATE = ("years apart", "years later on the left")


def _field_names(role: Role) -> tuple[str, ...]:
    if role in _WORDED:
        return _FIELD_WORDED
    return _FIELD_DATE if role is Role.DATE else _FIELD_MEASURED


def _field(x: Value, y: Value) -> tuple[float, ...]:
    if not isinstance(x, str) or not isinstance(y, str):
        return _gap(x, y)
    blank = (not x) + 2 * (not y)
    if blank:
        return (blank, *(NAN,) * 6)
    left, right = set(tokens(x)), set(tokens(y))
    return (0, *_similarities(x, y), len(left & right) / max(len(left | right), 1))


def _fields_of_their_own(schema: Schema) -> list[int]:
    """Columns the general evidence does not already describe in full.

    It says everything there is to say about a lone title, number or date, so repeating that
    per field would only cost time.
    """
    roles = Counter(f.role for f in schema.paired)
    return [
        i
        for i, f in enumerate(schema.paired)
        if f.role in (Role.TEXT, Role.CODE) or roles[f.role] > 1
    ]


def evidence_names(schema: Schema) -> tuple[str, ...]:
    """What :meth:`Comparer.evidence` returns under this schema, column by column."""
    fields = [schema.paired[i] for i in _fields_of_their_own(schema)]
    return GENERAL + tuple(
        f"[{f.name}] {name}" for f in fields for name in _field_names(f.role)
    )


class Comparer:
    """Compares rows of two lists under one schema, weighing words by those lists."""

    def __init__(
        self, schema: Schema, left: Iterable[Row], right: Iterable[Row]
    ) -> None:
        self.schema = schema
        self.names = evidence_names(schema)
        self._own = _fields_of_their_own(schema)
        self._seen = Statistics(
            text
            for rows, side in ((left, "left"), (right, "right"))
            for text in (self._record(row, side) for row in rows)
        )

    def _record(self, row: Row, side: str) -> str:
        names = [getattr(f, side) for f in self.schema.fields if f.role in _WORDED]
        return " ".join(
            filter(None, (normalise(row.fields.get(n) or "") for n in names if n))
        )

    def left(self, row: Row) -> Profile:
        return self._profile(row, "left")

    def right(self, row: Row) -> Profile:
        return self._profile(row, "right")

    def _profile(self, row: Row, side: str) -> Profile:
        values: list[Value] = []
        columns: dict[Role, list[Value]] = {role: [] for role in Role}
        for field in self.schema.paired:
            text = row.fields.get(getattr(field, side)) or ""
            value: Value = normalise(text)
            if field.role is Role.DATE:
                value = day(text)
            elif field.role in _MEASURED:
                value = number(text)
            values.append(value)
            columns[field.role].append(value)
        return Profile(values, columns, self._record(row, side), self._seen)

    def evidence(self, pairs: Iterable[tuple[Profile, Profile]]) -> Floats:
        """One row per pair, in the order of ``names``."""
        rows = [
            [
                *(v for _, measure in _GENERAL for v in measure(a, b)),
                *(v for i in self._own for v in _field(a.values[i], b.values[i])),
            ]
            for a, b in pairs
        ]
        return np.array(rows, dtype=np.float32).reshape(-1, len(self.names))


# Evidence worth ranking against a record's other candidates: good general measures of
# likeness, none of which needs a label.
RANKED = (
    "record: shared words",
    "record: shared character runs",
    "title: shared words",
    "title: shared character runs",
    "title: overlap both ways",
    "title: left explained allowing typos",
    "codes: longest left one found",
)


RIVALRY: tuple[str, ...] = tuple(
    f"rivals for the {side} record: lead in {ranked}"
    for side in ("left", "right")
    for ranked in RANKED
)


class Rivals:
    """How far each pair leads the other candidates of one of its records.

    Keeps the best two values per record, never the pairs, so memory grows with the number of
    records however many candidates each has. How many there are is left out on purpose: it
    says how candidates were chosen, not what is true, and misleads when that changes.
    """

    def __init__(self, records: int) -> None:
        self._best = np.zeros((records, 2, len(RANKED)), dtype=np.float32)

    def add(self, record: Ints, ranked: Floats) -> None:
        """Take in pairs, in any order and in as many batches as needed."""
        touched, local = np.unique(record, return_inverse=True)
        for column in range(len(RANKED)):
            values = np.nan_to_num(ranked[:, column])
            order = np.lexsort((-values, local))
            group = local[order]
            place = np.arange(len(group)) - np.searchsorted(group, group)
            top = place < 2
            found = np.zeros((len(touched), 2), dtype=np.float32)
            found[group[top], place[top]] = values[order][top]
            merged = np.sort(np.hstack([self._best[touched, :, column], found]), axis=1)
            self._best[touched, :, column] = merged[:, :1:-1]

    def evidence(self, record: Ints, ranked: Floats) -> Floats:
        """Each pair's lead over the best other candidate, negative when it is behind.

        Having no rival is not missing evidence: nothing else resembles the record at all, so
        the lead is over zero.
        """
        best, second = self._best[record, 0], self._best[record, 1]
        return ranked - np.where(ranked >= best, second, best)


CONFIRMED: tuple[str, ...] = (
    "confirmed links: others of the left record",
    "confirmed links: others of the right record",
)


class Confirmed:
    """Links a person has already accepted: a reason to doubt a second one for a record.

    A pair's own link is never counted. With no links at all the counts are NaN rather than
    0, because "nobody has checked" must not read as "checked, and there is none".
    """

    def __init__(
        self, links: Iterable[tuple[str, str]], *, one_list: bool = False
    ) -> None:
        self._links = set(links)
        if one_list:  # where a link is the same link whichever record comes first
            self._links = {(min(link), max(link)) for link in self._links}
        self._left = Counter(left for left, _ in self._links)
        self._right = Counter(right for _, right in self._links)
        if one_list:
            self._left = self._right = self._left + self._right
            self._links |= {(b, a) for a, b in self._links}

    def evidence(self, pairs: Sequence[tuple[str, str]]) -> Floats:
        if not self._links:
            return np.full((len(pairs), 2), NAN, dtype=np.float32)
        counts = [
            (
                self._left[a] - ((a, b) in self._links),
                self._right[b] - ((a, b) in self._links),
            )
            for a, b in pairs
        ]
        return np.array(counts, dtype=np.float32).reshape(-1, 2)


# A column is judged on this many of its values; more would not change the answer.
_JUDGED = 2000
_MOSTLY = 0.8

_MONEY_HEADER = re.compile(r"price|cost|amount|msrp|total|fee|salary|revenue|balance")
_CODE_HEADER = re.compile(
    r"\b(id|sku|upc|ean|mpn|vat|tel|zip|asin)\b"
    r"|code|model|gtin|isbn|phone|mobile|fax|iban|account|serial|partn|regist|email"
)
_TITLE_HEADER = re.compile(
    r"name|title|product|company|organi[sz]ation|business|merchant|customer|supplier|vendor"
)
_PERSON_NAME = re.compile(r"^(first|last|middle|given|family|sur|fore)name$")

_HAS_CURRENCY = re.compile(r"[$€£¥]|^[A-Z]{3}\s?\d|\d\s?[A-Z]{3}$")
_WHOLE_DATE = re.compile(
    r"(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})([T ].*)?"
)
_WHOLE_YEAR = re.compile(r"(1[89]\d\d|20\d\d)(\.0)?")
# At least seven digits, grouped or prefixed the way no plain number is.
_DIALLED = re.compile(r"(?=.*([+(]|\d[ \-]))([^\w,]*\d){7,}[^\w,]*")


def infer_schema(left: Sequence[Row], right: Sequence[Row]) -> Schema:
    """Guess which columns correspond and what each holds, from a sample of both lists.

    A guess is a starting point for a person to correct. Columns that look alike nowhere are
    kept on their own side, where they still count as part of the record's words.
    """
    ours, theirs = _columns(left), _columns(right)
    pairs = _pair_columns(ours, theirs)
    fields = [
        Field(a, b, _role(f"{_header(a)} {_header(b)}", [*ours[a], *theirs[b]]))
        for a, b in pairs
    ]
    lone = [
        Field(a, None, _role(_header(a), ours[a])) for a in ours if a not in dict(pairs)
    ]
    paired_right = {b for _, b in pairs}
    lone += [
        Field(None, b, _role(_header(b), theirs[b]))
        for b in theirs
        if b not in paired_right
    ]
    values = [[*ours[a], *theirs[b]] for a, b in pairs]
    return Schema((*_with_titles(fields, values, len(left) + len(right)), *lone))


def _columns(rows: Sequence[Row]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for row in rows[:_JUDGED]:
        for name, value in row.fields.items():
            column = found.setdefault(name, [])
            if value and value.strip():
                column.append(value.strip())
    return found


def _header(name: str) -> str:
    return _SQUEEZE.sub("", normalise(name))


def _pair_columns(
    ours: Mapping[str, list[str]], theirs: Mapping[str, list[str]]
) -> list[tuple[str, str]]:
    """Best-matching columns first; each is used once."""
    likeness = {
        (a, b): _column_likeness(a, ours[a], b, theirs[b]) for a in ours for b in theirs
    }
    pairs: dict[str, str] = {}
    for (a, b), score in sorted(likeness.items(), key=lambda item: -item[1]):
        if score >= 0.5 and a not in pairs and b not in pairs.values():
            pairs[a] = b
    return [(a, pairs[a]) for a in ours if a in pairs]


def _column_likeness(a: str, ours: list[str], b: str, theirs: list[str]) -> float:
    """Same header, else same kind of column with values or headers in common."""
    header, other = _header(a), _header(b)
    if header == other:
        return 2.0
    role, other_role = _role(header, ours), _role(other, theirs)
    alike = fuzz.ratio(header, other) / 100
    if role in _MEASURED or other_role in _MEASURED:
        if role is not other_role and {role, other_role} != {Role.MONEY, Role.NUMBER}:
            return 0.0
        return (
            alike
            if role is Role.NUMBER and other_role is Role.NUMBER
            else 0.5 + alike / 2
        )
    named = _TITLE_HEADER.search(header) and _TITLE_HEADER.search(other)
    same_code = role is Role.CODE and other_role is Role.CODE
    return max(
        alike,
        _cosine(_wording(ours), _wording(theirs)),
        0.5 if named or same_code else 0,
    )


def _wording(values: Iterable[str]) -> Vector:
    counted = Counter(w for v in values for w in tokens(normalise(v)))
    return _unit({w: _damp(n) for w, n in counted.items()})


def _role(header: str, values: Sequence[str]) -> Role:
    def share(test: Callable[[str], object]) -> float:
        return sum(bool(test(v)) for v in values) / len(values)

    if not values:
        return Role.TEXT
    if share(_WHOLE_DATE.fullmatch) >= _MOSTLY:
        return Role.DATE
    if share(_WHOLE_YEAR.fullmatch) >= _MOSTLY and not _MONEY_HEADER.search(header):
        return Role.DATE
    if share(lambda v: _DIALLED.fullmatch(v) or "@" in v) >= _MOSTLY:
        return Role.CODE
    if share(lambda v: not math.isnan(number(v))) >= _MOSTLY:
        if _MONEY_HEADER.search(header) or share(_HAS_CURRENCY.search) >= 1 - _MOSTLY:
            return Role.MONEY
        long = share(lambda v: v.isdigit() and len(v) >= 7) >= _MOSTLY
        return Role.CODE if long or _CODE_HEADER.search(header) else Role.NUMBER
    digits = share(_DIGIT.search)
    words = sum(len(v.split()) for v in values) / len(values)
    needed = 0.5 if _CODE_HEADER.search(header) else _MOSTLY
    return Role.CODE if digits >= needed and words < 2 else Role.TEXT


def _with_titles(
    fields: list[Field], values: Sequence[Sequence[str]], rows: int
) -> list[Field]:
    """Pick the column that names the record: by its header, else the most telling one."""

    def telling(i: int) -> tuple[bool, float]:
        field, cells = fields[i], values[i]
        header = _header(field.left or "") + " " + _header(field.right or "")
        words = sum(len(v.split()) for v in cells) / max(len(cells), 1)
        return bool(_TITLE_HEADER.search(header)), len(set(cells)) / rows / (
            1 + words / 20
        )

    people = [
        i for i, f in enumerate(fields) if _PERSON_NAME.match(_header(f.left or ""))
    ]
    worded = [i for i, f in enumerate(fields) if f.role is Role.TEXT]
    fallback = worded or [i for i, f in enumerate(fields) if f.role is Role.CODE]
    chosen = people or [max(fallback, key=telling)] if fallback else []
    return [
        Field(f.left, f.right, Role.TITLE) if i in chosen else f
        for i, f in enumerate(fields)
    ]
