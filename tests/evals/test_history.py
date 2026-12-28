# SPDX-License-Identifier: MIT
"""Old labelled pairs, made from invented lists and without a network (ADR-0004)."""

from __future__ import annotations

import gzip
import json
import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from evals import fresh, history
from evals.fresh_sources import Record, Source, Web

NAMES = [
    "zorbel",
    "quillo",
    "frabjit",
    "mimsor",
    "tovean",
    "brillig",
    "wabent",
    "gimblet",
    "raskin",
    "outgrab",
]
SOURCE = Source("Invented", "none needed", "https://example.invalid")


def item(number: int, side: str, dated: str = "2026-03-04", brand: str = "") -> Record:
    """Thing ``number`` as one of two lists writes it, with its code left in the name."""
    first, second = NAMES[number % 10], NAMES[number // 10 % 10]
    code = f"9{number:09d}"
    return Record(
        f"{side}-{number}",
        {"name": f"{first} {second} {number} {code}", "brand": brand, "size": ""},
        code,
        dated,
    )


def past(left: list[Record], right: list[Record]) -> history.Past:
    return history.Past(
        left=lambda web: left,
        right=lambda web, drawn: right,
        sound=lambda code: True,
        naming=("name", "brand"),
        telling=("brand", "size"),
        sources=(SOURCE, SOURCE),
        credit=("Thank the left.", "Thank the right."),
    )


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
    """Runs the command on two lists, beside a fresh collection that shows two records."""
    tested = tmp_path / "dryrun"
    context = {
        "left_id": fresh._hashed(7, "left", "left-1"),
        "candidates": [{"right_id": fresh._hashed(7, "right", "right-2"), "right": {}}],
    }
    fresh._write(tested / "manifest.jsonl", [{"since": "2026-12-14", "seed": 7}])
    fresh._write(tested / "pairs" / "products.context.jsonl", [context])

    def run(made: history.Past, queries: int = 550, fewest: int = 0) -> Path:
        monkeypatch.setattr(history, "PAST", {"products": made})
        monkeypatch.setattr(history, "QUERIES", queries)
        monkeypatch.setattr(history, "FEWEST_MATCHES", fewest)
        out = tmp_path / "data"
        options = {"--out": out, "--raw": tmp_path / "raw", "--tested": tested}
        assert (
            history.main([str(part) for pair in options.items() for part in pair]) == 0
        )
        return out / "history-products"

    return run


def lines(folder: Path) -> dict[str, list[dict[str, Any]]]:
    return {
        part: [json.loads(line) for line in (folder / f"{part}.jsonl").open()]
        for part in ("train", "valid")
    }


def ids(rows: list[dict[str, Any]], side: str) -> set[str]:
    return {row[f"{side}_id"] for row in rows}


def test_pairs_are_labelled_by_a_code_that_neither_record_shows(
    lab: Callable[..., Path],
) -> None:
    both = [[item(n, side) for n in range(100)] for side in ("left", "right")]
    parts = lines(lab(past(*both)))
    rows = parts["train"] + parts["valid"]
    assert set(rows[0]) == {"pair_id", "left_id", "right_id", "left", "right", "label"}
    for row in rows:
        ours, theirs = (row[side]["name"].split() for side in ("left", "right"))
        assert row["label"] == (ours == theirs)
        assert (
            len(ours) == len(theirs) == 3
        )  # two words and the number; the code is gone
    assert 0.2 < len(ids(parts["valid"], "left")) / 99 < 0.3


def test_no_record_of_either_list_is_in_both_files(lab: Callable[..., Path]) -> None:
    both = [[item(n, side) for n in range(100)] for side in ("left", "right")]
    folder = lab(past(*both))
    parts = lines(folder)
    for side in ("left", "right"):
        assert not ids(parts["train"], side) & ids(parts["valid"], side)
    assert (
        "Dropped so that no record is in both files: "
        in (folder / "SOURCES.md").read_text()
    )


def test_records_too_new_undated_unsound_or_shown_by_a_fresh_collection_are_left_out(
    lab: Callable[..., Path],
) -> None:
    left = [item(n, "left") for n in range(60)]
    right = [item(n, "right") for n in range(60)]
    left[3] = item(3, "left", dated="2026-12-01")
    right[4] = item(4, "right", dated="2026-12-05")
    left[5] = replace(left[5], shared_id=None)
    left[7] = item(7, "left", dated="")
    made = replace(past(left, right), sound=lambda code: code != "9000000006")
    parts = lines(lab(made))
    rows = parts["train"] + parts["valid"]
    shown = {
        side: {row[side]["name"].split()[2] for row in rows}
        for side in ("left", "right")
    }
    assert shown["left"].isdisjoint({"1", "3", "5", "6", "7"})
    assert shown["right"].isdisjoint({"2", "4", "6"})
    assert len(shown["left"]) > 50


def test_matches_are_added_only_when_too_few_come_up_and_the_page_says_so(
    lab: Callable[..., Path],
) -> None:
    both = [[item(n, side) for n in range(100)] for side in ("left", "right")]
    folder = lab(past(*both), queries=10, fewest=25)
    text = (folder / "SOURCES.md").read_text(encoding="utf-8")
    assert "As the index offered them: 100 pairs" in text
    assert "to reach 25: 1" in text
    rows = [row for part in lines(folder).values() for row in part]
    assert sum(row["label"] for row in rows) == 25
    assert all(
        said in text for said in ("Thank the left.", "Thank the right.", "none needed")
    )
    assert "2026-03-04 to 2026-03-04" in text


PRODUCTS = history.PAST["products"]


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (
            ("Zorbel Bar", "Quillo", "12 oz"),
            ("ZORBEL BAR, BAR", "QUILLO", "12 oz/340 g"),
            True,
        ),
        (("Zorbel Bar", "", ""), ("Zorbel Bar", "Quillo", "40 g"), True),
        (
            ("Quillo Zorbel and Oat Bar", "", ""),
            ("Zorbel & Oat Bar", "Quillo", ""),
            True,
        ),
        (("Zorbel Bar", "Quillo", "12 oz"), ("Zorbel Bar", "Quillo", "15 oz"), False),
        (("Zorbel Bar", "Quillo", ""), ("Zorbel Bar", "Mimsor", ""), False),
        (("Zorbel Bar", "Quillo", ""), ("Zorbel Oat Bar", "Quillo", ""), False),
    ],
)
def test_a_pair_nothing_tells_apart_is_no_example_of_a_difference(
    left: tuple[str, str, str], right: tuple[str, str, str], expected: bool
) -> None:
    ours, theirs = (
        dict(zip(("name", "brand", "size"), side, strict=True))
        for side in (left, right)
    )
    assert history.indistinct(ours, theirs, PRODUCTS) is expected


def test_such_a_pair_is_dropped_when_its_codes_differ(lab: Callable[..., Path]) -> None:
    right = [item(n, "right") for n in range(40)]
    second = replace(right[9], key="second", shared_id="9999999999")
    folder = lab(past([item(n, "left") for n in range(40)], [*right, second]))
    assert (
        "nothing to tell them apart, and dropped: 1"
        in (folder / "SOURCES.md").read_text()
    )


def test_records_of_one_thing_stay_on_one_side() -> None:
    entity = {f"{n}{copy}": f"r{n}" for n in range(20) for copy in "ab"}
    pairs = [{"left_id": a, "right_id": b, "label": 1} for a, b in entity.items()]
    parts = history.split(pairs, entity, random.Random(1))
    assert [len(parts[name]) for name in ("train", "valid")] == [30, 10]


def test_a_barcode_is_sound_when_its_last_digit_fits() -> None:
    assert history.barcode("4006381333931")
    assert not history.barcode("4006381333932")


def test_a_preprint_servers_own_doi_is_no_label() -> None:
    sound = history.PAST["papers"].sound
    assert sound("10.5555/abc.1")
    assert not sound("10.48550/arxiv.3001.1")


def test_only_products_people_described_themselves_are_read_from_the_export(
    tmp_path: Path,
) -> None:
    columns = [
        "code",
        "creator",
        "last_modified_t",
        "last_modified_by",
        "product_name",
        "brands",
        "quantity",
        "countries_tags",
        "brand_owner",
        "owner",
    ]
    sold = "en:canada,en:united-states"
    rows = [
        [
            "4006381333931",
            "app",
            "1767225600",
            "",
            'Zorbel "Oat" Bar',
            "Quillo",
            "40 g",
            sold,
        ],
        ["1", "usda-ndb-import", "1767225600", "", "Copied", "", "", sold],
        ["2", "app", "1767225600", "org-database-usda", "Copied", "", "", sold],
        ["3", "app", "1767225600", "", "Copied", "", "", sold, "Quillo Inc"],
        [
            "4",
            "app",
            "1767225600",
            "",
            "The maker's own",
            "",
            "",
            sold,
            "",
            "org-quillo",
        ],
        ["5", "app", "1767225600", "", "", "", "", sold],
        ["6", "app", "1767225600", "", "Sold elsewhere", "", "", "en:france"],
    ]
    table = "\n".join(
        "\t".join(row + [""] * (len(columns) - len(row))) for row in [columns, *rows]
    )
    name = "en.openfoodfacts.org.products.csv.gz"
    (tmp_path / name).write_bytes(gzip.compress(f"{table}\n".encode()))
    (record,) = history.open_food_facts_export(Web(tmp_path, tmp_path / "log"))
    assert record == Record(
        "4006381333931",
        {"name": 'Zorbel "Oat" Bar', "brand": "Quillo", "size": "40 g"},
        "4006381333931",
        "2026-01-01",
    )


def test_each_domain_is_read_up_to_the_cut_and_no_further(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def get(self: Web, url: str) -> bytes:
        asked.append(url)
        if "arxiv" in url:
            return b"<OAI-PMH/>"
        if "crossref" in url:
            return b'{"message": {"items": []}}'
        return b'{"releases": []}'

    monkeypatch.setattr(Web, "get", get)
    web = Web(tmp_path, tmp_path / "log")
    left = [Record("3001.1", {}, "10.5555/abc.1", "2026-11-20")]
    assert not list(history.PAST["companies"].left(web))
    assert not list(history.PAST["papers"].left(web))
    assert not list(history.PAST["papers"].right(web, left))
    assert "updatedTo=2026-11-30T23:59:59" in asked[0]
    assert "until=2026-11-30" in asked[1]
    assert "until-created-date:2026-11-30,until-update-date:2026-11-30" in asked[2]
    assert "from-created-date:2000-01-01" in asked[2]
