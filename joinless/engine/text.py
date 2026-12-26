# SPDX-License-Identifier: MIT
"""Reading raw field values: missing values, normal forms, numbers, dates and codes.

Everything here is standard library only and works on one value at a time; the feature
module calls it once per record (ADR-0009, prepare once, compare many).

**Model numbers are the point of this module.** Two product listings that read almost
the same and are different products usually differ in one place: the model, part or
version number. :func:`extract_codes` pulls those out of free text in a normal form
(case folded, separators removed) so that ``DSC-W120``, ``dsc w120`` and ``DSCW120``
meet, and :func:`extract_numbers` does the same for quantities, converting a few common
unit families (storage, frequency, length, mass) so ``1TB`` meets ``1000 GB``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import date, datetime

_MISSING_STRINGS = frozenset({"", "nan", "null", "none", "n/a", "na", "-", "?"})

_SEPARATORS = re.compile(r"[-_./]")
_RAW_TOKEN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_NON_WORD = re.compile(r"[^\w.]+|(?<!\d)\.|\.(?!\d)|_")
_PURE_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_HAS_LETTER = re.compile(r"[a-z]")
_HAS_DIGIT = re.compile(r"\d")

# unit -> (canonical unit, factor to the canonical unit)
_UNITS: dict[str, tuple[str, float]] = {
    "kb": ("gb", 1e-6),
    "mb": ("gb", 1e-3),
    "gb": ("gb", 1.0),
    "tb": ("gb", 1e3),
    "khz": ("ghz", 1e-6),
    "mhz": ("ghz", 1e-3),
    "ghz": ("ghz", 1.0),
    "hz": ("ghz", 1e-9),
    "mm": ("mm", 1.0),
    "cm": ("mm", 10.0),
    "m": ("mm", 1000.0),
    "in": ("in", 1.0),
    "inch": ("in", 1.0),
    "g": ("g", 1.0),
    "kg": ("g", 1000.0),
    "lb": ("lb", 1.0),
    "lbs": ("lb", 1.0),
    "oz": ("oz", 1.0),
    "ml": ("ml", 1.0),
    "l": ("ml", 1000.0),
    "w": ("w", 1.0),
    "mah": ("mah", 1.0),
    "mp": ("mp", 1.0),
    "x": ("x", 1.0),
}
_MEASURE = re.compile(
    r"(\d+(?:\.\d+)?)(" + "|".join(sorted(_UNITS, key=len, reverse=True)) + r")"
)
_SHORT_PREFIX_MAX = 4
# Short words that precede a model number in prose and are never part of it.
_NOT_PREFIXES = frozenset(
    {"a", "an", "and", "as", "at", "by", "for", "from", "in", "is", "it", "its", "new"}
    | {"of", "on", "or", "the", "to", "with"}
)

_DATE_FORMATS = (
    "%m/%d/%Y",
    "%Y/%m/%d",
    "%d %B %Y",
    "%B %d, %Y",
    "%d %b %Y",
    "%b %d, %Y",
)
# A number with at most a short currency or unit mark before or after it.
_NUMERIC_TEXT = re.compile(
    r"(?:[^\w\s+-]{0,3}|[a-z]{1,4}\s+)\s*"
    r"([+-]?[\d.,]*\d)(e[+-]?\d+)?"
    r"\s*(?:[^\w\s]{0,3}|[a-z]{1,4})",
    re.IGNORECASE,
)
_THOUSANDS = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+")


def is_missing(value: object) -> bool:
    """True for ``None``, NaN, blank strings and the usual placeholders (``n/a`` ...)."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return isinstance(value, str) and value.strip().casefold() in _MISSING_STRINGS


def normalize(value: str) -> str:
    """Case folded, accents removed, punctuation to spaces (decimal points kept)."""
    folded = unicodedata.normalize("NFKD", value.casefold())
    ascii_only = "".join(c for c in folded if not unicodedata.combining(c))
    return " ".join(_NON_WORD.sub(" ", ascii_only).split())


def _number_text(value: float) -> str:
    return f"{value:.6g}"


def _measure(token: str) -> str | None:
    match = _MEASURE.fullmatch(token)
    if match is None:
        return None
    unit, factor = _UNITS[match.group(2)]
    return _number_text(float(match.group(1)) * factor) + unit


def _is_code(token: str) -> bool:
    letters = _HAS_LETTER.search(token) is not None
    digits = _HAS_DIGIT.search(token) is not None
    return (letters and digits) or (token.isdigit() and len(token) >= 4)


def _scan(text: str) -> tuple[frozenset[str], frozenset[str]]:
    codes: set[str] = set()
    numbers: set[str] = set()
    raw = _RAW_TOKEN.findall(text.casefold())
    for position, token in enumerate(raw):
        following = raw[position + 1] if position + 1 < len(raw) else ""
        if _PURE_NUMBER.fullmatch(token):
            measured = _measure(token + following)
            numbers.add(measured or _number_text(float(token)))
            if measured is None and _is_code(token):
                codes.add(token)
            continue
        measured = _measure(token)
        if measured is not None:
            numbers.add(measured)
            continue
        parts = _SEPARATORS.split(token)
        joined = "".join(parts)
        if not _is_code(joined):
            if (
                token.isalpha()
                and len(token) <= _SHORT_PREFIX_MAX
                and token not in _NOT_PREFIXES
                and _is_code("".join(_SEPARATORS.split(following)))
            ):
                codes.add(token + "".join(_SEPARATORS.split(following)))
            continue
        codes.add(joined)
        codes.update(p for p in parts if p != joined and _is_code(p))
    return frozenset(codes), frozenset(numbers)


def extract_codes(text: str) -> frozenset[str]:
    """Model, part and version numbers in ``text``, separators removed, case folded."""
    return _scan(text)[0]


def extract_numbers(text: str) -> frozenset[str]:
    """Quantities in ``text`` as canonical strings, units converted where known."""
    return _scan(text)[1]


def _read_number(text: str) -> float | None:
    match = _NUMERIC_TEXT.fullmatch(text.strip())
    if match is None:
        return None
    body, exponent = match.group(1), match.group(2) or ""
    if "," in body and "." in body:
        decimal = "," if body.rindex(",") > body.rindex(".") else "."
        body = body.replace("." if decimal == "," else ",", "").replace(",", ".")
    elif "," in body:
        body = (
            body.replace(",", "")
            if _THOUSANDS.fullmatch(body)
            else body.replace(",", ".")
        )
    try:
        return float(body + exponent)
    except ValueError:
        return None


def parse_number(value: object) -> float | None:
    """A float read through currency marks, thousands separators, decimal commas and
    exponents (``$1,299.99``, ``€ 104,30``, ``3.19E1``), else ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return None if math.isnan(value) else float(value)
    return _read_number(str(value))


def looks_numeric(value: object) -> bool:
    """True when ``value`` is a number, or a string that is one apart from a currency
    or unit mark: ``$10.00`` and ``12 USD`` are numeric, ``Model 500`` is not."""
    return parse_number(value) is not None


def parse_date(value: object) -> float | None:
    """The proleptic ordinal of the day ``value`` names, else ``None``."""
    if isinstance(value, date):
        return float(value.toordinal())
    if not isinstance(value, str):
        return None
    text = value.strip()
    try:
        return float(datetime.fromisoformat(text).toordinal())
    except ValueError:
        pass
    for pattern in _DATE_FORMATS:
        try:
            return float(datetime.strptime(text, pattern).toordinal())
        except ValueError:
            continue
    return None
