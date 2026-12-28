# SPDX-License-Identifier: MIT
"""Lists, labelled pairs and links as CSV and JSON Lines files (RFC-0006).

Read one row at a time, so a list may be larger than memory. A row that is not well formed
stops the read with its file and line (ADR-0013): skipping it would lose a record silently.
The messages never quote a value, because they end up in terminals and logs.
"""

from __future__ import annotations

import csv
import inspect
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar
from xml.etree.ElementTree import ParseError

from joinless.engine.sanctions import (
    ListedParty,
    read_eu,
    read_ofac,
    read_uk,
    read_un,
)
from joinless.engine.types import Decision, Link, Row

_SANCTIONS: dict[str, Callable[..., list[ListedParty]]] = {
    "eu": read_eu,
    "ofac": read_ofac,
    "uk": read_uk,
    "un": read_un,
}
_Parsed = TypeVar("_Parsed")

# A quote left open takes in the rest of the file, so there has to be a limit. Python's own,
# 131,072 characters, is less than one long document.
LONGEST_CELL = 16 * 1024 * 1024

_LINK_COLUMNS = ("left", "right", "probability", "decision", "reason")


class BadRow(ValueError):
    """A row that cannot be read as one."""


def read_rows(path: Path) -> Iterator[Row]:
    """A list: a column ``id`` that is unique in it, and any other columns."""
    return _parsed(path, row_of)


def read_pairs(path: Path) -> Iterator[tuple[Row, Row, int]]:
    """Labelled pairs: ``left_id``, ``right_id``, ``label``, and ``left_`` and ``right_``
    before the name of every other column."""
    return _parsed(path, _pair_of)


def row_of(cells: Mapping[str, str]) -> Row:
    if not cells.get("id"):
        raise BadRow("the row has no 'id'")
    return Row(
        cells["id"], {name: text for name, text in cells.items() if name != "id"}
    )


def cells_of(document: object) -> dict[str, str]:
    """A parsed JSON object as text by name; a ``null`` is a missing value."""
    if not isinstance(document, dict):
        raise BadRow("the row is not an object")
    cells: dict[str, str] = {}
    for name, value in document.items():
        if isinstance(value, bool):
            value = str(value).lower()
        if isinstance(value, str):
            cells[name] = value
        elif value is not None:
            raise BadRow(f"{name!r} is neither text nor a number")
    try:
        "".join(cells.values()).encode()
    except UnicodeEncodeError as error:
        raise BadRow("the row holds half a character (a lone surrogate)") from error
    return cells


def parse_json(text: str | bytes) -> Any:
    """JSON with numbers left as they were written: 1.50 is a price and 007 is not 7."""
    try:
        return json.loads(text, parse_int=str, parse_float=str)
    except (ValueError, RecursionError) as error:
        raise BadRow("not valid JSON") from error


def write_links(path: Path, links: Iterable[Link]) -> Counter[Decision]:
    """Write the links and count the answers. Only JSON Lines has room for the evidence.

    The file appears once it is whole, so an interrupted run cannot pass for a finished one.
    """
    kind = _format(path)
    counts: Counter[Decision] = Counter()
    partial = path.with_name(f"{path.name}.partial")
    try:
        with partial.open("w", encoding="utf-8", newline="") as file:
            table = csv.writer(file, lineterminator="\n")
            if kind == ".csv":
                table.writerow(_LINK_COLUMNS)
            for link in links:
                if kind == ".csv":
                    table.writerow([getattr(link, name) for name in _LINK_COLUMNS])
                else:
                    file.write(json.dumps(asdict(link)) + "\n")
                counts[link.decision] += 1
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return counts


def read_sanctions(lists: Iterable[Sequence[str]]) -> list[ListedParty]:
    """Every list given, each as its name and then its files."""
    listed: list[ListedParty] = []
    for name, *files in lists:
        if name not in _SANCTIONS:
            known = ", ".join(_SANCTIONS)
            raise ValueError(f"unknown sanctions list {name!r}; known: {known}")
        read = _SANCTIONS[name]
        try:
            inspect.signature(read).bind(*files)
        except TypeError as error:
            raise ValueError(
                f"wrong number of files for the sanctions list {name!r}"
            ) from error
        try:
            listed += read(*map(Path, files))
        except ParseError as error:
            raise ValueError(
                f"{', '.join(files)}: not a readable list: {error}"
            ) from error
    return listed


def _format(path: Path) -> str:
    kind = path.suffix.lower()
    if kind not in (".csv", ".jsonl"):
        raise ValueError(f"{path}: expected a .csv or .jsonl file")
    return kind


def _parsed(
    path: Path, parse: Callable[[Mapping[str, str]], _Parsed]
) -> Iterator[_Parsed]:
    read = _csv_cells if _format(path) == ".csv" else _json_cells
    return _located(path, read(path), parse)


def _located(
    path: Path,
    found: Iterator[tuple[int, dict[str, str]]],
    parse: Callable[[Mapping[str, str]], _Parsed],
) -> Iterator[_Parsed]:
    for line, cells in found:
        with _at(path, line):
            parsed = parse(cells)
        yield parsed


@contextmanager
def _at(path: Path, line: int) -> Iterator[None]:
    try:
        yield
    except (BadRow, csv.Error) as error:
        raise BadRow(f"{path}:{line}: {error}") from error


def _lines(path: Path) -> Iterator[str]:
    with path.open("rb") as file:
        for number, line in enumerate(file):
            try:
                text = line.decode("utf-8" if number else "utf-8-sig")
            except UnicodeDecodeError as error:
                raise BadRow("not UTF-8 text") from error
            yield text


def _csv_cells(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    """Each row by column name, with the line it starts on: a quoted cell may span lines."""
    csv.field_size_limit(LONGEST_CELL)
    table = csv.reader(_lines(path), strict=True)
    with _at(path, 1):
        header = next(table, None)
        if not header:
            raise BadRow("no header")
        if len(set(header)) < len(header):
            raise BadRow("two columns share a name")
    while True:
        line = table.line_num + 1
        with _at(path, line):
            row = next(table, None)
            if row is None:
                return
            if not row:
                continue
            if len(row) != len(header):
                raise BadRow(f"{len(row)} cells under {len(header)} columns")
        yield line, dict(zip(header, row, strict=True))


def _json_cells(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    lines, line = _lines(path), 0
    while True:
        line += 1
        with _at(path, line):
            text = next(lines, None)
            if text is None:
                return
            if not text.strip():
                continue
            cells = cells_of(parse_json(text))
        yield line, cells


def _pair_of(cells: Mapping[str, str]) -> tuple[Row, Row, int]:
    if cells.get("label") not in ("0", "1"):
        raise BadRow("the label must be 0 or 1")
    return _side(cells, "left"), _side(cells, "right"), int(cells["label"])


def _side(cells: Mapping[str, str], side: str) -> Row:
    start = f"{side}_"
    if not cells.get(f"{start}id"):
        raise BadRow(f"the {side} row has no 'id'")
    return row_of(
        {
            name.removeprefix(start): text
            for name, text in cells.items()
            if name.startswith(start)
        }
    )
