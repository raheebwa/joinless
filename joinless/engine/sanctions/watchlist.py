# SPDX-License-Identifier: MIT
"""Watchlists read from local files: the layouts the lists are published in.

Nothing here touches the network; ``scripts/fetch_sanctions_lists.py`` downloads the
public lists into a local cache, and :func:`load_watchlist` reads that cache (or any
file or directory you name). Three layouts are understood:

- **US OFAC SDN** (public domain, a work of the US Government): a directory holding
  ``SDN.CSV`` and optionally ``ALT.CSV`` (aliases) and ``ADD.CSV`` (addresses), as
  published by the Treasury, or the ``SDN.CSV`` file itself. Individuals' names are
  published ``SURNAME, Given``; they are shown ``Given SURNAME``. Birth dates and
  countries (nationality, citizenship, place of birth) come from the remarks, and
  countries from the addresses too.
- **UK Sanctions List** CSV (Open Government Licence v3.0): one row per name, grouped
  by ``Unique ID``; the primary name and every alias or non-Latin spelling are kept.
- **JSON Lines** for your own list: ``{"id", "name", "aliases"?, "kind"?,
  "birth_dates"?, "countries"?}`` per line. ``kind`` is one of ``person``,
  ``organization``, ``vessel``, ``aircraft``.

A directory is read recursively and every list in it is loaded; other files (such as
the fetch manifest) are ignored. Entry ids are prefixed with their source (``ofac:``,
``uk:``, or a JSON Lines file's stem) so lists never collide.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from joinless.engine.sanctions.names import KINDS

OFAC_SOURCE = "us-ofac-sdn"
UK_SOURCE = "uk-sanctions-list"

_OFAC_NULL = "-0-"
_OFAC_KINDS = {"individual": "person", "vessel": "vessel", "aircraft": "aircraft"}
_UK_KINDS = {"individual": "person", "entity": "organization", "ship": "vessel"}
_MONTHS = {
    m: i
    for i, m in enumerate(
        (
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
        ),
        start=1,
    )
}
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_DOB_PHRASE = re.compile(
    rf"\bdob\s+(circa\s+)?(?:(\d{{1,2}})\s+)?(?:({_MON})\s+)?(\d{{4}})"
    rf"(?:\s+to\s+(?:\d{{1,2}}\s+)?(?:{_MON}\s+)?(\d{{4}}))?",
    re.IGNORECASE,
)
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DMY = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_YEAR = re.compile(r"^\s*(\d{4})\s*$")
_COUNTRY_REMARK = re.compile(
    r"^(?:alt\.\s+)?(?:nationality|citizen)\s+(.+)$", re.IGNORECASE
)
_POB_REMARK = re.compile(r"^(?:alt\.\s+)?pob\s+(.+)$", re.IGNORECASE)
_UK_COUNTRY_SPLIT = re.compile(r"\(\d+\)|[,;]")


class WatchlistError(ValueError):
    """A watchlist file cannot be read as any layout this module knows."""


@dataclass(frozen=True, slots=True)
class BirthDate:
    """A birth year range, and the exact ISO day when the list gives one."""

    year_from: int
    year_to: int
    exact: str | None

    def contains_year(self, year: int) -> bool:
        return self.year_from <= year <= self.year_to


@dataclass(frozen=True, slots=True)
class Entry:
    """One listed person, organisation, vessel or aircraft."""

    id: str
    source: str
    name: str
    aliases: tuple[str, ...] = ()
    kind: str | None = None
    birth_dates: tuple[BirthDate, ...] = ()
    countries: frozenset[str] = frozenset()
    programs: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


def normalise_country(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


def _exact(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def parse_birth_dates(text: str) -> tuple[BirthDate, ...]:
    """Birth dates in list remarks (``DOB ...`` phrases) or a bare date value."""
    found: list[BirthDate] = []
    for m in _DOB_PHRASE.finditer(text):
        circa, day, month, year, until = m.groups()
        y = int(year)
        exact = None
        if day and month:
            exact = _exact(y, _MONTHS[month[:3].casefold()], int(day))
        if until:
            found.append(BirthDate(y, int(until), None))
        elif circa:
            found.append(BirthDate(y - 1, y + 1, None))
        else:
            found.append(BirthDate(y, y, exact))
    if found or re.search(r"\bdob\b", text, re.IGNORECASE):
        return tuple(found)
    if iso := _ISO.search(text):
        y = int(iso[1])
        return (BirthDate(y, y, _exact(y, int(iso[2]), int(iso[3]))),)
    if dmy := _DMY.search(text):
        y = int(dmy[3])
        return (BirthDate(y, y, _exact(y, int(dmy[2]), int(dmy[1]))),)
    if year := _YEAR.match(text):
        y = int(year[1])
        return (BirthDate(y, y, None),)
    return ()


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(v for v in values if v))


# -- OFAC ---------------------------------------------------------------------------


def _ofac_rows(path: Path) -> list[list[str]]:
    if not path.exists():
        return []
    text = path.read_bytes().decode("latin-1").replace("\x1a", "")
    return [
        [None if c.strip() == _OFAC_NULL else c.strip() for c in row]  # type: ignore[misc]
        for row in csv.reader(io.StringIO(text))
        if row
    ]


def _ofac_display(name: str, kind: str | None) -> str:
    if kind == "person" and name.count(",") == 1:
        surname, given = (part.strip() for part in name.split(","))
        return f"{given} {surname}"
    return name


def _find(directory: Path, name: str) -> Path:
    for child in directory.iterdir():
        if child.name.casefold() == name:
            return child
    return directory / name


def _load_ofac(directory: Path) -> list[Entry]:
    aliases: dict[str, list[str]] = {}
    for row in _ofac_rows(_find(directory, "alt.csv")):
        if len(row) > 3 and row[3]:
            aliases.setdefault(row[0], []).append(row[3])
    countries: dict[str, set[str]] = {}
    for row in _ofac_rows(_find(directory, "add.csv")):
        if len(row) > 4 and row[4]:
            countries.setdefault(row[0], set()).add(normalise_country(row[4]))
    entries = []
    for row in _ofac_rows(_find(directory, "sdn.csv")):
        ent, name, sdn_type, program = row[0], row[1], row[2], row[3]
        remarks = row[11] if len(row) > 11 and row[11] else ""
        kind = _OFAC_KINDS.get((sdn_type or "").casefold(), "organization")
        found = set(countries.get(ent, ()))
        for part in remarks.split(";"):
            part = part.strip().rstrip(".")
            if m := _COUNTRY_REMARK.match(part):
                found.add(normalise_country(m[1]))
            elif m := _POB_REMARK.match(part):
                found.add(normalise_country(m[1].split(",")[-1]))
        entries.append(
            Entry(
                id=f"ofac:{ent}",
                source=OFAC_SOURCE,
                name=_ofac_display(str(name), kind),
                aliases=_unique(_ofac_display(a, kind) for a in aliases.get(ent, ())),
                kind=kind,
                birth_dates=parse_birth_dates(remarks),
                countries=frozenset(found),
                programs=_unique(p.strip(" []") for p in (program or "").split("]")),
            )
        )
    return entries


# -- UK -----------------------------------------------------------------------------


def _load_uk(path: Path) -> list[Entry]:
    lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    if lines and lines[0].startswith("Report Date"):
        lines = lines[1:]
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in csv.DictReader(io.StringIO("".join(lines))):
        grouped.setdefault(row["Unique ID"], []).append(row)
    entries = []
    for uid, rows in grouped.items():
        primary: list[str] = []
        scripts: list[str] = []
        others: list[str] = []
        dobs: list[BirthDate] = []
        found: set[str] = set()
        for row in rows:
            given = [row.get(f"Name {i}", "").strip() for i in range(1, 6)]
            full = " ".join(p for p in (*given, row.get("Name 6", "").strip()) if p)
            is_primary = row.get("Name type", "").strip().casefold() == "primary name"
            (primary if is_primary else others).append(full)
            non_latin = row.get("Name non-latin script", "").strip()
            (scripts if is_primary else others).append(non_latin)
            dobs.extend(parse_birth_dates(row.get("D.O.B", "")))
            for column in ("Nationality(/ies)", "Address Country", "Country of birth"):
                for part in _UK_COUNTRY_SPLIT.split(row.get(column, "")):
                    if part.strip():
                        found.add(normalise_country(part))
        names = _unique([*primary, *scripts, *others])
        if not names:
            continue
        kind = _UK_KINDS.get(rows[0].get("Designation Type", "").strip().casefold())
        entries.append(
            Entry(
                id=f"uk:{uid}",
                source=UK_SOURCE,
                name=names[0],
                aliases=names[1:],
                kind=kind,
                birth_dates=tuple(dict.fromkeys(dobs)),
                countries=frozenset(found),
                programs=_unique(r.get("Regime Name", "").strip() for r in rows),
            )
        )
    return entries


# -- JSON Lines ---------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[Entry]:
    entries = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise WatchlistError(f"{where}: not valid JSON") from None
        if not isinstance(row, dict):
            raise WatchlistError(f"{where}: each line must be a JSON object")
        if "id" not in row or "name" not in row:
            raise WatchlistError(f"{where}: an entry needs 'id' and 'name'")
        kind = row.get("kind")
        if kind is not None and kind not in KINDS:
            raise WatchlistError(f"{where}: kind must be one of {KINDS}, not {kind!r}")
        entries.append(
            Entry(
                id=f"{path.stem}:{row['id']}",
                source=path.stem,
                name=str(row["name"]),
                aliases=_unique(str(a) for a in row.get("aliases", ())),
                kind=kind,
                birth_dates=tuple(
                    d
                    for value in row.get("birth_dates", ())
                    for d in parse_birth_dates(str(value))
                ),
                countries=frozenset(
                    normalise_country(c) for c in row.get("countries", ())
                ),
            )
        )
    return entries


# -- dispatch -----------------------------------------------------------------------


def _is_uk(path: Path) -> bool:
    with path.open(encoding="utf-8-sig") as handle:
        head = handle.readline() + handle.readline()
    return head.startswith("Report Date") or ("Unique ID" in head and "Name 6" in head)


def _load_file(path: Path) -> list[Entry] | None:
    suffix = path.suffix.casefold()
    if path.name.casefold() == "sdn.csv":
        return _load_ofac(path.parent)
    if suffix == ".jsonl":
        return _load_jsonl(path)
    if suffix == ".csv":
        if _is_uk(path):
            return _load_uk(path)
        raise WatchlistError(f"{path}: not a known watchlist layout")
    return None


def _load_any(path: Path) -> list[Entry] | None:
    if path.is_file():
        return _load_file(path)
    if any(child.name.casefold() == "sdn.csv" for child in path.iterdir()):
        return _load_ofac(path)
    loaded: list[Entry] | None = None
    for child in sorted(path.iterdir()):
        found = _load_any(child)
        if found is not None:
            loaded = [*(loaded or []), *found]
    return loaded


def load_watchlist(path: str | Path) -> list[Entry]:
    """Every entry in a watchlist file, or in every list under a directory."""
    path = Path(path)
    if not path.exists():
        raise WatchlistError(f"{path}: does not exist")
    loaded = _load_any(path)
    if loaded is None:
        raise WatchlistError(
            f"{path}: no watchlist found (see joinless.engine.sanctions)"
        )
    return loaded
