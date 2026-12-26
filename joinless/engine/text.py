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
# A number with a decimal part after a short word is a price or a size, not the rest
# of a model number ("blue 199.99").
_DECIMAL = re.compile(r"\d+\.\d+")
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
    "inches": ("in", 1.0),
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
    "megapixel": ("mp", 1.0),
    "megapixels": ("mp", 1.0),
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

# Short words that follow a model number in prose and are never its suffix.
_NOT_SUFFIXES = frozenset({"a", "an", "as", "at", "by", "in", "of", "on", "or", "to"})
_SUFFIX_MAX = 2
# A model number ending in a letter or two after its digits: "qx1100is", "ab12b".
_SUFFIXED = re.compile(rf"([a-z0-9]*[a-z][a-z0-9]*\d)([a-z]{{1,{_SUFFIX_MAX}}})")
_QUANTITY = re.compile(r"([\d.]+(?:e[+-]\d+)?)([a-z]+)")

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
            measured = _measure(token + following) if following.isalpha() else None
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
                and not _DECIMAL.fullmatch(following)
                and _is_code("".join(_SEPARATORS.split(following)))
            ):
                codes.add(token + "".join(_SEPARATORS.split(following)))
            continue
        codes.add(joined)
        codes.update(p for p in parts if p != joined and _is_code(p))
        codes.update(_suffixed(joined, following))
    return frozenset(codes), frozenset(numbers)


def _suffixed(code: str, following: str) -> set[str]:
    """The other spelling of a model number with a short letter suffix.

    A suffix of a letter or two is written joined on one list and apart on another
    ("QX1100IS", "QX1100 IS"). The apart spelling also gives the joined one, and the
    joined spelling also gives its stem, so the two spellings carry the same codes,
    while two suffixes of one stem ("QX1100B", "QX1100C") still differ.
    """
    out = set()
    stem = _SUFFIXED.fullmatch(code)
    if stem is not None:
        out.add(stem.group(1))
    if (
        code[-1].isdigit()
        and following.isalpha()
        and len(following) <= _SUFFIX_MAX
        and following not in _NOT_SUFFIXES
    ):
        out.add(code + following)
    return out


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


def quantities_by_unit(numbers: frozenset[str]) -> dict[str, frozenset[str]]:
    """The quantities of :func:`extract_numbers` that carry a unit, by unit.

    Bare numbers (prices, years, counts) are left out: two listings of one product
    often differ in price, while two that state different capacities, sizes or
    resolutions in the same unit ("8gb", "16gb") are different products.
    """
    grouped: dict[str, set[str]] = {}
    for number in numbers:
        unit = _QUANTITY.fullmatch(number)
        if unit is not None:
            grouped.setdefault(unit.group(2), set()).add(number)
    return {unit: frozenset(values) for unit, values in grouped.items()}


# The most a rounded quantity may differ from the precise one, as a share of it.
_ROUNDING_SHARE = 0.05


def _value_and_step(quantity: str) -> tuple[float, float]:
    """A quantity's value and the size of the last digit it was stated to."""
    match = _QUANTITY.fullmatch(quantity)
    assert match is not None
    digits = match.group(1)
    if "e" in digits:
        return float(digits), 0.0
    _, _, decimals = digits.partition(".")
    return float(digits), 10.0 ** -len(decimals)


def _same_quantity(x: str, y: str) -> bool:
    (value_x, step_x), (value_y, step_y) = _value_and_step(x), _value_and_step(y)
    if step_x == step_y:
        return value_x == value_y
    coarse, step, fine = value_x, step_x, value_y
    if step_y > step_x:
        coarse, step, fine = value_y, step_y, value_x
    # Rounded to the coarse value's last digit, or cut there, and close: "2.0 GHz"
    # reads as "2ghz", whose last digit cannot tell it from 2.2.
    slack = step * 1e-9
    rounds = coarse - step / 2 - slack <= fine < coarse + step - slack
    return rounds and abs(fine - coarse) <= _ROUNDING_SHARE * abs(coarse)


def quantities_agree(a: frozenset[str], b: frozenset[str]) -> bool:
    """Whether two sets of quantities in one unit share a value, up to rounding.

    One listing states "10.1 megapixels" where another rounds to "10 megapixel", and
    both describe one camera, so a value agrees with a less precise one that it rounds
    or cuts to, if within 5% of it: 10.1 and 9.9 agree with 10, 10.1 not with 11, 2.2
    not with 2, 2.7 not with 2.5, 8 not with 16.
    """
    return any(_same_quantity(x, y) for x in a for y in b)
