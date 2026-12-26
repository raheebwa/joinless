# SPDX-License-Identifier: MIT
"""Loading watchlists from local files in their published layouts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _sanctions_fixtures import write_ofac, write_uk

from joinless.engine.sanctions.watchlist import (
    BirthDate,
    Entry,
    WatchlistError,
    load_watchlist,
    parse_birth_dates,
)


def _by_id(entries: list[Entry]) -> dict[str, Entry]:
    return {e.id: e for e in entries}


def test_an_ofac_directory_yields_one_entry_per_listing_with_its_aliases(
    tmp_path: Path,
) -> None:
    entries = _by_id(load_watchlist(write_ofac(tmp_path / "ofac")))
    assert set(entries) == {f"ofac:{n}" for n in (101, 102, 103, 104, 105)}
    tarek = entries["ofac:101"]
    assert tarek.name == "Tarek Omar VELLONI"
    assert tarek.aliases == ("Tarik AL-VELLONI", "ABU OMAR")
    assert tarek.kind == "person"
    assert tarek.source == "us-ofac-sdn"
    assert tarek.programs == ("SDGT",)


def test_ofac_types_map_to_person_organisation_vessel_and_aircraft(
    tmp_path: Path,
) -> None:
    entries = _by_id(load_watchlist(write_ofac(tmp_path / "ofac")))
    assert entries["ofac:102"].kind == "organization"
    assert entries["ofac:104"].kind == "vessel"
    assert entries["ofac:102"].name == "VAROKIN TRADING CO., LTD."


def test_ofac_remarks_give_birth_dates_and_countries(tmp_path: Path) -> None:
    entries = _by_id(load_watchlist(write_ofac(tmp_path / "ofac")))
    tarek = entries["ofac:101"]
    assert tarek.birth_dates == (
        BirthDate(1971, 1971, "1971-03-14"),
        BirthDate(1972, 1972, None),
    )
    assert tarek.countries == frozenset({"ostrelia"})
    assert entries["ofac:103"].birth_dates == (BirthDate(1960, 1962, None),)
    assert entries["ofac:103"].countries == frozenset({"bentiqa"})
    assert entries["ofac:102"].countries == frozenset({"marvexo"})
    assert entries["ofac:105"].birth_dates == ()


def test_an_ofac_sdn_file_can_be_named_directly(tmp_path: Path) -> None:
    directory = write_ofac(tmp_path / "ofac")
    assert len(load_watchlist(directory / "SDN.CSV")) == 5


def test_an_ofac_directory_without_alias_or_address_files_still_loads(
    tmp_path: Path,
) -> None:
    directory = write_ofac(tmp_path / "ofac")
    (directory / "ALT.CSV").unlink()
    (directory / "ADD.CSV").unlink()
    entries = _by_id(load_watchlist(directory))
    assert entries["ofac:101"].aliases == ()


def test_the_uk_list_groups_name_rows_by_listing(tmp_path: Path) -> None:
    entries = _by_id(
        load_watchlist(write_uk(tmp_path / "uk" / "UK-Sanctions-List.csv"))
    )
    assert set(entries) == {"uk:XYZ0001", "uk:XYZ0002", "uk:XYZ0003"}
    boris = entries["uk:XYZ0001"]
    assert boris.name == "Boris Ilyich KRAVTSOV"
    assert boris.aliases == ("Борис Кравцов", "Borys KRAVTSOFF")
    assert boris.kind == "person"
    assert boris.birth_dates == (BirthDate(1966, 1966, "1966-11-07"),)
    assert boris.countries == frozenset({"marvexo"})
    assert boris.source == "uk-sanctions-list"
    assert entries["uk:XYZ0002"].kind == "organization"
    assert entries["uk:XYZ0002"].countries == frozenset({"bentiqa"})
    assert entries["uk:XYZ0003"].kind == "vessel"
    assert entries["uk:XYZ0003"].birth_dates == (BirthDate(1950, 1950, None),)


def test_the_uk_list_loads_without_its_report_date_line(tmp_path: Path) -> None:
    path = write_uk(tmp_path / "uk.csv", report_line=False)
    assert len(load_watchlist(path)) == 3


def test_an_entry_lists_its_primary_name_first_then_its_aliases(
    tmp_path: Path,
) -> None:
    entries = _by_id(load_watchlist(write_ofac(tmp_path / "ofac")))
    assert entries["ofac:105"].names == ("Karim VELLONI", "Karim VELONI")


def test_a_json_lines_watchlist_is_read_as_documented(tmp_path: Path) -> None:
    path = tmp_path / "own.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "c-1",
                "name": "Brigitta Osterhagen",
                "aliases": ["B. Osterhagen"],
                "kind": "person",
                "birth_dates": ["1960-02-03", "1961"],
                "countries": ["Bentiqa"],
            }
        )
        + "\n\n"
        + json.dumps({"id": "c-2", "name": "Varokin"})
        + "\n"
    )
    entries = _by_id(load_watchlist(path))
    assert entries["own:c-1"].aliases == ("B. Osterhagen",)
    assert entries["own:c-1"].birth_dates == (
        BirthDate(1960, 1960, "1960-02-03"),
        BirthDate(1961, 1961, None),
    )
    assert entries["own:c-1"].countries == frozenset({"bentiqa"})
    assert entries["own:c-2"].kind is None
    assert entries["own:c-2"].source == "own"


def test_a_directory_of_lists_loads_every_list_inside_it(tmp_path: Path) -> None:
    write_ofac(tmp_path / "cache" / "us-ofac-sdn")
    write_uk(tmp_path / "cache" / "uk-sanctions-list" / "UK-Sanctions-List.csv")
    (tmp_path / "cache" / "manifest.json").write_text("{}")
    entries = load_watchlist(tmp_path / "cache")
    assert {e.source for e in entries} == {"us-ofac-sdn", "uk-sanctions-list"}


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('{"name": "x"}\n', "'id' and 'name'"),
        ("[1]\n", "JSON object"),
        ("{bad\n", "not valid JSON"),
        ('{"id": 1, "name": "x", "kind": "planet"}\n', "kind"),
    ],
)
def test_a_malformed_json_lines_watchlist_is_refused(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(content)
    with pytest.raises(WatchlistError, match=message):
        load_watchlist(path)


def test_a_path_that_holds_no_list_is_refused(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello")
    with pytest.raises(WatchlistError, match="no watchlist"):
        load_watchlist(tmp_path)
    with pytest.raises(WatchlistError, match="no watchlist"):
        load_watchlist(tmp_path / "notes.txt")
    with pytest.raises(WatchlistError, match="does not exist"):
        load_watchlist(tmp_path / "absent")


def test_a_csv_that_is_neither_layout_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(WatchlistError, match="not a known watchlist layout"):
        load_watchlist(path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DOB 01 Feb 1950", [BirthDate(1950, 1950, "1950-02-01")]),
        ("DOB Feb 1950", [BirthDate(1950, 1950, None)]),
        ("DOB circa 1950", [BirthDate(1949, 1951, None)]),
        (
            "DOB 1950 to 1953; alt. DOB 1960",
            [
                BirthDate(1950, 1953, None),
                BirthDate(1960, 1960, None),
            ],
        ),
        ("1950-02-01", [BirthDate(1950, 1950, "1950-02-01")]),
        ("01/02/1950", [BirthDate(1950, 1950, "1950-02-01")]),
        ("00/02/1950", [BirthDate(1950, 1950, None)]),
        ("DOB 31 Feb 1950", [BirthDate(1950, 1950, None)]),
        ("no date here", []),
    ],
)
def test_birth_dates_are_read_from_the_forms_lists_use(
    text: str, expected: list[BirthDate]
) -> None:
    assert parse_birth_dates(text) == tuple(expected)


def test_a_birth_date_agrees_with_a_year_inside_its_range() -> None:
    circa = BirthDate(1949, 1951, None)
    assert circa.contains_year(1950)
    assert not circa.contains_year(1953)
