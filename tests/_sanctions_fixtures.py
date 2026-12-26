# SPDX-License-Identifier: MIT
"""Invented watchlists in the published file layouts (ADR-0004: synthetic only).

The layouts copy the US OFAC SDN CSV files (``SDN.CSV``, ``ALT.CSV``, ``ADD.CSV``:
no header, ``-0-`` for empty, a trailing Ctrl-Z byte) and the UK Sanctions List CSV
(a ``Report Date`` line, then one row per name). Every name, date and place is made
up.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

NULL = "-0- "

SDN_ROWS = [
    # ent_num, name, type, program, title, call sign, vessel type, tonnage, GRT,
    # flag, owner, remarks
    [
        "101",
        "VELLONI, Tarek Omar",
        "individual",
        "SDGT",
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        "DOB 14 Mar 1971; alt. DOB 1972; POB Qarvesh, Ostrelia; nationality Ostrelia.",
    ],
    [
        "102",
        "VAROKIN TRADING CO., LTD.",
        NULL,
        "IRAN",
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        "Website www.example.invalid.",
    ],
    [
        "103",
        "OSTERHAGEN, Brigitta",
        "individual",
        "UKRAINE-EO13660",
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        "DOB circa 1960 to 1962; citizen Bentiqa.",
    ],
    [
        "104",
        "QUILMET STAR",
        "vessel",
        "SDGT",
        NULL,
        NULL,
        "Crude Oil Tanker",
        NULL,
        NULL,
        NULL,
        NULL,
        "Vessel Registration Identification IMO 0000000.",
    ],
    [
        "105",
        "VELLONI, Karim",
        "individual",
        "SDGT",
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
    ],
]
ALT_ROWS = [
    ["101", "1", "aka", "AL-VELLONI, Tarik", NULL],
    ["101", "2", "fka", "ABU OMAR", NULL],
    ["102", "3", "aka", "VAROKIN INTERNATIONAL", NULL],
    ["105", "4", "aka", "VELONI, Karim", NULL],
    ["105", "5", "aka", NULL, NULL],
]
ADD_ROWS = [
    ["102", "1", "Unit 1", "Port Zundrel", "Marvexo", NULL],
    ["102", "2", NULL, NULL, NULL, NULL],
]


def _ofac_csv(rows: list[list[str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("ascii") + b"\x1a"


def write_ofac(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SDN.CSV").write_bytes(_ofac_csv(SDN_ROWS))
    (directory / "ALT.CSV").write_bytes(_ofac_csv(ALT_ROWS))
    (directory / "ADD.CSV").write_bytes(_ofac_csv(ADD_ROWS))
    return directory


UK_HEADER = [
    "Last Updated",
    "Unique ID",
    "Name 6",
    "Name 1",
    "Name 2",
    "Name 3",
    "Name 4",
    "Name 5",
    "Name type",
    "Alias strength",
    "Name non-latin script",
    "Designation Type",
    "Address Country",
    "D.O.B",
    "Nationality(/ies)",
    "Country of birth",
    "Regime Name",
]


def _uk_row(**values: str) -> list[str]:
    return [values.get(column, "") for column in UK_HEADER]


UK_ROWS = [
    _uk_row(
        **{
            "Unique ID": "XYZ0001",
            "Name 6": "KRAVTSOV",
            "Name 1": "Boris",
            "Name 2": "Ilyich",
            "Name type": "Primary name",
            "Name non-latin script": "Борис Кравцов",
            "Designation Type": "Individual",
            "D.O.B": "07/11/1966",
            "Nationality(/ies)": "Marvexo",
            "Regime Name": "Invented Regime",
        }
    ),
    _uk_row(
        **{
            "Unique ID": "XYZ0001",
            "Name 6": "KRAVTSOFF",
            "Name 1": "Borys",
            "Name type": "Alias",
            "Alias strength": "Good quality a.k.a",
            "Designation Type": "Individual",
            "D.O.B": "07/11/1966",
        }
    ),
    _uk_row(
        **{
            "Unique ID": "XYZ0002",
            "Name 6": "ZUNDREL HOLDINGS LIMITED",
            "Name type": "Primary Name",
            "Designation Type": "Entity",
            "Address Country": "Bentiqa",
        }
    ),
    _uk_row(
        **{
            "Unique ID": "XYZ0003",
            "Name 6": "MARVEXO DAWN",
            "Name type": "Primary name",
            "Designation Type": "Ship",
            "D.O.B": "00/00/1950",
        }
    ),
    _uk_row(
        **{
            "Unique ID": "XYZ0004",
            "Name 6": "",
            "Name type": "Alias",
            "Designation Type": "Individual",
        }
    ),
]


def write_uk(path: Path, *, report_line: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    if report_line:
        buffer.write("Report Date: 01-Jan-2026\n")
    writer = csv.writer(buffer)
    writer.writerow(UK_HEADER)
    writer.writerows(UK_ROWS)
    path.write_text(buffer.getvalue(), encoding="utf-8-sig")
    return path
