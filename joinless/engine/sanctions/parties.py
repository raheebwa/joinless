# SPDX-License-Identifier: MIT
"""Who is asked about, and who is listed."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum


class Kind(StrEnum):
    """What sort of party a name belongs to."""

    PERSON = "person"
    ORGANISATION = "organisation"
    VESSEL = "vessel"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Birth:
    """A date of birth as far as it is known. Month and day are 0 when it is not."""

    first_year: int
    last_year: int
    month: int = 0
    day: int = 0

    def __str__(self) -> str:
        if self.day:
            return f"{self.first_year:04}-{self.month:02}-{self.day:02}"
        if self.first_year == self.last_year:
            return str(self.first_year)
        return f"{self.first_year}-{self.last_year}"


@dataclass(frozen=True, slots=True)
class Party:
    """The customer or payment party to screen. Only the name is required.

    ``birth`` is a date or a year as text; ``countries`` are names or ISO codes.
    """

    name: str
    aliases: tuple[str, ...] = ()
    birth: str = ""
    countries: tuple[str, ...] = ()
    identifiers: tuple[str, ...] = ()
    kind: Kind = Kind.UNKNOWN


@dataclass(frozen=True, slots=True)
class ListedName:
    """One name of a listed party. ``weak`` is the list's own warning that it is broad."""

    text: str
    weak: bool = False


@dataclass(frozen=True, slots=True)
class ListedParty:
    """One entry of one sanctions list, main name first."""

    source: str
    id: str
    kind: Kind
    names: tuple[ListedName, ...]
    births: tuple[Birth, ...] = ()
    countries: tuple[str, ...] = ()
    identifiers: tuple[str, ...] = ()
    un_reference: str = ""


_MONTHS = (
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
)
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_WORDS = re.compile(r"\b(\d{1,2}) ([a-z]{3})[a-z]* (\d{4})\b")
_SLASHES = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b")
_YEAR = re.compile(r"(?<!\d)(?:1[89]|20)\d\d(?!\d)")


def parse_birth(text: str) -> Birth | None:
    """Read a birth date in any format the lists use, or None when it holds no year.

    Day and month are read as day first in ``03/04/1980``; the comparison allows for the
    other order. 1 January is kept as a bare year, because it stands for "unknown day".
    """
    lowered = text.lower()
    years = [int(year) for year in _YEAR.findall(lowered)]
    if not years:
        return None
    first, last = min(years), max(years)
    if first == last:
        if found := _ISO.search(lowered):
            return _dated(first, int(found[2]), int(found[3]))
        if (found := _WORDS.search(lowered)) and found[2] in _MONTHS:
            return _dated(first, _MONTHS.index(found[2]) + 1, int(found[1]))
        if found := _SLASHES.search(lowered):
            return _dated(first, int(found[2]), int(found[1]))
        if "circa" in lowered or "approx" in lowered:
            return Birth(first - 1, last + 1)
    return Birth(first, last)


def _dated(year: int, month: int, day: int) -> Birth:
    if month > 12 and day <= 12:
        month, day = day, month
    if (month, day) == (1, 1) or not (1 <= month <= 12 and 1 <= day <= 31):
        return Birth(year, year)
    return Birth(year, year, month, day)


# Many unrelated Russian companies share a KPP: it says where a company pays tax. Only its
# label, or its place after a ten-digit INN, tells it from a passport number.
TAX_OFFICE_LABEL = re.compile(r"\b(?:KPP|PPC|КПП)\b", re.IGNORECASE)
_TAX_OFFICE = re.compile(
    rf"({TAX_OFFICE_LABEL.pattern}\W*|\b\d{{10}}\s*/\s*)\d{{9}}\b", re.IGNORECASE
)
# Signs that a field describes its number, or may hold more than one.
_DESCRIBED = re.compile(
    r"[^\W\d_]{4,}|[:;,/()\n]|\b(?:INN|TIN|no)\b|\d{5,}\s+\S*\d{5,}", re.IGNORECASE
)
_CODE_RUN = re.compile(
    r"(?:\b(?!INN|TIN)([A-Z]{1,3}) )?([^\W_]*\d[^\W_]*(?:-[^\W_]+)*)"
)
# Russian series are typed with whichever letters are at hand.
_LOOKALIKES = str.maketrans("АВЕКМНОРСТУХ", "ABEKMHOPCTYX")


def identifier_codes(text: str) -> tuple[str, ...]:
    """The numbers in a field as they are compared; empty when it holds none long enough.

    Lists write "passport no. D00000898" or two numbers in one field, and each must be
    found by itself. A series set apart from its number is given both ways.
    """
    text = _TAX_OFFICE.sub(r"\1 ", text)
    parts = []
    if _DESCRIBED.search(text):
        for series, run in _CODE_RUN.findall(text):
            parts += [run, series + run]
    codes = [_clean_identifier(part) for part in (*parts, text)]
    return tuple(dict.fromkeys(code for code in codes if len(code) >= 5))


def _clean_identifier(text: str) -> str:
    """Letters and digits only, so spacing and punctuation never hide an equal number."""
    text = unicodedata.normalize("NFKC", text).upper().translate(_LOOKALIKES)
    return "".join(
        str(unicodedata.decimal(char, char)) for char in text if char.isalnum()
    ).removeprefix("IMO")
