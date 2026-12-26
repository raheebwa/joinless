# SPDX-License-Identifier: MIT
"""Files in and out of the engine's command line.

Records are **JSON Lines** (one object per line) or **CSV** with a header row; the
choice is made by the file's suffix (``.csv`` is CSV, anything else is JSON Lines).
Every record needs an ``id``. In a CSV every value is a string and an empty cell is
read as missing (``None``), because a CSV cannot tell "empty" from "absent".

Labelled pairs use the same two formats with the columns ``left_id``, ``right_id``
and, where labels are needed, ``label`` (``1``/``0``, ``true``/``false``,
``yes``/``no``, or JSON booleans and integers).

Scored pairs are written as JSON Lines, one object per pair with the fields
``left_id``, ``right_id``, ``probability``, ``decision`` and ``reason``.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from joinless.engine.matcher import ScoredPair

_TRUE = frozenset({"1", "true", "yes", "y", "t"})
_FALSE = frozenset({"0", "false", "no", "n", "f"})


class InputError(ValueError):
    """A file the engine was given cannot be read as documented."""


def _rows(
    path: Path, header: str | None = None
) -> Iterator[tuple[int, dict[str, Any]]]:
    """``(line_number, row)`` for each row of a CSV or JSON Lines file.

    ``header`` names a column a CSV must declare in its header row.
    """
    try:
        handle = path.open(encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise InputError(f"{path}: cannot be read ({exc.strerror})") from None
    with handle:
        if path.suffix.casefold() == ".csv":
            reader = csv.DictReader(handle)
            if header is not None and header not in (reader.fieldnames or ()):
                raise InputError(f"{path}: a CSV here needs an {header!r} column")
            for row in reader:
                yield (
                    reader.line_num,
                    {k: (v if v != "" else None) for k, v in row.items()},
                )
            return
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise InputError(f"{path}:{number}: not valid JSON") from None
            if not isinstance(row, dict):
                raise InputError(f"{path}:{number}: each line must be a JSON object")
            yield number, row


def read_records(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Every record in ``path``; see the module docstring for the formats."""
    path = Path(path)
    records = []
    for number, row in _rows(path, header="id"):
        if "id" not in row or row["id"] is None:
            raise InputError(f"{path}:{number}: record has no 'id' field")
        records.append(row)
    return records


def _label(value: object, where: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    text = str(value).strip().casefold()
    if text in _TRUE:
        return 1
    if text in _FALSE:
        return 0
    raise InputError(f"{where}: label {value!r} is neither a match nor a non-match")


def read_pairs(
    path: str | os.PathLike[str], *, labelled: bool
) -> list[tuple[Any, ...]]:
    """``(left_id, right_id, label)`` or, unlabelled, ``(left_id, right_id)``."""
    path = Path(path)
    needed = ("left_id", "right_id", "label") if labelled else ("left_id", "right_id")
    pairs: list[tuple[Any, ...]] = []
    for number, row in _rows(path):
        where = f"{path}:{number}"
        for column in needed:
            if row.get(column) is None:
                raise InputError(f"{where}: pair has no {column!r} field")
        if labelled:
            pairs.append((row["left_id"], row["right_id"], _label(row["label"], where)))
        else:
            pairs.append((row["left_id"], row["right_id"]))
    return pairs


def scored_to_dict(pair: ScoredPair) -> dict[str, Any]:
    """One scored pair as the documented output object."""
    return {
        "left_id": pair.left_id,
        "right_id": pair.right_id,
        "probability": pair.probability,
        "decision": str(pair.decision),
        "reason": pair.reason,
    }


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[Mapping[str, Any]]) -> int:
    """Write one JSON object per line; returns how many lines were written."""
    count = 0
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
