# SPDX-License-Identifier: MIT
"""Lists read from disk become rows, or say exactly where they are broken (ADR-0013)."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from joinless.engine import files
from joinless.engine.files import (
    BadRow,
    read_pairs,
    read_rows,
    read_sanctions,
    write_links,
)
from joinless.engine.types import Decision, Link, Row

UN_LIST = """<CONSOLIDATED_LIST><INDIVIDUALS><INDIVIDUAL>
<DATAID>1</DATAID><FIRST_NAME>Zorvane</FIRST_NAME><SECOND_NAME>Quillmarrow</SECOND_NAME>
</INDIVIDUAL></INDIVIDUALS></CONSOLIDATED_LIST>"""


def written(directory: Path, name: str, content: str | bytes) -> Path:
    path = directory / name
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    return path


def link(left: str = "a", decision: Decision = Decision.MATCH) -> Link:
    return Link(left, "b", 0.93, decision, "93% likely, or so", {"title: ratio": 0.5})


def test_a_csv_list_is_read_as_text_under_its_header(tmp_path: Path) -> None:
    path = written(tmp_path, "l.csv", 'id,name,price\n007,"Quillon, clear",1.50\n8,,\n')

    assert list(read_rows(path)) == [
        Row("007", {"name": "Quillon, clear", "price": "1.50"}),
        Row("8", {"name": "", "price": ""}),
    ]


def test_a_json_list_keeps_numbers_as_they_were_written(tmp_path: Path) -> None:
    path = written(
        tmp_path,
        "l.jsonl",
        '{"id": 7, "price": 1.50, "new": true, "used": false, "size": null}\n\n'
        '{"id": "8", "name": "Marrowick"}\n',
    )

    assert list(read_rows(path)) == [
        Row("7", {"price": "1.50", "new": "true", "used": "false"}),
        Row("8", {"name": "Marrowick"}),
    ]


def test_the_mark_spreadsheets_put_before_the_header_is_not_part_of_it(
    tmp_path: Path,
) -> None:
    path = written(tmp_path, "L.CSV", b"\xef\xbb\xbfid,name\r\n\r\n1,Quillon\r\n")

    assert list(read_rows(path)) == [Row("1", {"name": "Quillon"})]


def test_a_cell_may_hold_a_long_document(tmp_path: Path) -> None:
    text = "Quillon " * 100_000
    path = written(tmp_path, "l.csv", f"id,name\n1,{text}\n")

    assert list(read_rows(path)) == [Row("1", {"name": text})]


def test_a_cell_past_the_limit_is_reported_rather_than_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(files, "LONGEST_CELL", 10)
    path = written(tmp_path, "l.csv", "id,name\n1,Quillon\n2,Quillon kettle\n")

    with pytest.raises(BadRow, match=r"l\.csv:3: field larger than field limit"):
        list(read_rows(path))


def test_rows_are_read_as_they_are_asked_for(tmp_path: Path) -> None:
    path = written(tmp_path, "l.csv", "id,name\n1,Quillon\n2,too,many\n")

    assert next(read_rows(path)).id == "1"


@pytest.mark.parametrize(
    ("name", "content", "where", "why"),
    [
        ("l.csv", "id,name\n1,a\n2,b,c\n", 3, "3 cells under 2 columns"),
        ("l.csv", 'id,name\n1,"a\nb"\n2\n', 4, "1 cells under 2 columns"),
        ("l.csv", "id,name\n,a\n", 2, "no 'id'"),
        ("l.csv", "name\na\n", 2, "no 'id'"),
        ("l.csv", 'id,name\n1,"a\n2,b\n', 2, "unexpected end of data"),
        ("l.csv", "id,name,name\n1,a,b\n", 1, "two columns share a name"),
        ("l.csv", "", 1, "no header"),
        ("l.csv", b"id,name\n1,a\n2,\xff\n", 3, "not UTF-8"),
        ("l.jsonl", '{"id": 1}\n{"id": 2\n', 2, "not valid JSON"),
        ("l.jsonl", "[" * 200_000, 1, "not valid JSON"),
        ("l.jsonl", '\n["id"]\n', 2, "not an object"),
        ("l.jsonl", '{"name": "a"}\n', 1, "no 'id'"),
        ("l.jsonl", '{"id": 1, "tags": ["a"]}\n', 1, "'tags' is neither text nor"),
        ("l.jsonl", '{"id": 1, "size": NaN}\n', 1, "'size' is neither text nor"),
        ("l.jsonl", '{"id": 1, "name": "\\ud800"}\n', 1, "half a character"),
    ],
)
def test_a_broken_row_is_reported_with_its_file_and_line(
    tmp_path: Path, name: str, content: str | bytes, where: int, why: str
) -> None:
    path = written(tmp_path, name, content)

    with pytest.raises(BadRow) as caught:
        list(read_rows(path))

    assert str(caught.value).startswith(f"{path}:{where}: ")
    assert why in str(caught.value)


def test_a_file_of_unknown_format_is_refused_rather_than_guessed(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"list\.txt: expected a \.csv or \.jsonl"):
        read_rows(tmp_path / "list.txt")


@pytest.mark.parametrize(
    ("name", "content"),
    [
        (
            "p.csv",
            "left_id,left_name,right_id,right_title,label\n1,Quillon,9,Quilon,1\n",
        ),
        (
            "p.jsonl",
            json.dumps(
                {
                    "pair_id": "x",
                    "left_id": 1,
                    "left_name": "Quillon",
                    "right_id": 9,
                    "right_title": "Quilon",
                    "label": 1,
                }
            ),
        ),
    ],
)
def test_labelled_pairs_split_into_a_left_row_a_right_row_and_an_answer(
    tmp_path: Path, name: str, content: str
) -> None:
    path = written(tmp_path, name, content)

    assert list(read_pairs(path)) == [
        (Row("1", {"name": "Quillon"}), Row("9", {"title": "Quilon"}), 1)
    ]


@pytest.mark.parametrize(
    ("content", "why"),
    [
        ("left_id,right_id,label\n1,2,yes\n", "label must be 0 or 1"),
        ("left_id,right_id\n1,2\n", "label must be 0 or 1"),
        ("left_id,label\n1,1\n", "right row has no 'id'"),
    ],
)
def test_a_broken_pair_is_reported_with_its_file_and_line(
    tmp_path: Path, content: str, why: str
) -> None:
    path = written(tmp_path, "p.csv", content)

    with pytest.raises(BadRow, match=why) as caught:
        list(read_pairs(path))

    assert str(caught.value).startswith(f"{path}:2: ")


def test_links_written_as_json_carry_their_evidence(tmp_path: Path) -> None:
    path = tmp_path / "links.jsonl"

    counts = write_links(path, [link(), link("c", Decision.UNSURE)])

    first, second = map(json.loads, path.read_text().splitlines())
    assert first == {
        "left": "a",
        "right": "b",
        "probability": 0.93,
        "decision": "match",
        "reason": "93% likely, or so",
        "evidence": {"title: ratio": 0.5},
    }
    assert second["decision"] == "unsure"
    assert counts == {Decision.MATCH: 1, Decision.UNSURE: 1}


def test_links_written_as_csv_open_as_a_table(tmp_path: Path) -> None:
    path = tmp_path / "links.csv"

    write_links(path, [link()])

    with path.open(newline="") as file:
        assert list(csv.DictReader(file)) == [
            {
                "left": "a",
                "right": "b",
                "probability": "0.93",
                "decision": "match",
                "reason": "93% likely, or so",
            }
        ]


def test_an_interrupted_run_leaves_the_earlier_answer_and_no_half_written_one(
    tmp_path: Path,
) -> None:
    path = written(tmp_path, "links.csv", "earlier")

    def failing() -> Iterator[Link]:
        yield link()
        raise RuntimeError("out of paper")

    with pytest.raises(RuntimeError, match="out of paper"):
        write_links(path, failing())

    assert path.read_text() == "earlier"
    assert list(tmp_path.iterdir()) == [path]


def test_an_output_of_unknown_format_is_refused_before_any_work(tmp_path: Path) -> None:
    def untouched() -> Iterator[Link]:
        raise AssertionError("the links were asked for")
        yield

    with pytest.raises(ValueError, match="expected a .csv or .jsonl"):
        write_links(tmp_path / "links.xlsx", untouched())


def test_sanctions_lists_are_read_together(tmp_path: Path) -> None:
    un = str(written(tmp_path, "un.xml", UN_LIST))

    listed = read_sanctions([["un", un], ["un", un]])

    assert [party.names[0].text for party in listed] == ["Zorvane Quillmarrow"] * 2


@pytest.mark.parametrize(
    ("spec", "why"),
    [
        (["interpol", "x.xml"], "unknown sanctions list 'interpol'.*eu, ofac, uk, un"),
        (["un"], "wrong number of files for the sanctions list 'un'"),
        (["un", "a.xml", "b.xml"], "wrong number of files for the sanctions list 'un'"),
        (["un", "{broken}"], r"broken\.xml: not a readable list"),
    ],
)
def test_a_sanctions_list_that_cannot_be_read_is_refused(
    tmp_path: Path, spec: list[str], why: str
) -> None:
    broken = str(written(tmp_path, "broken.xml", "<CONSOLIDATED_LIST>"))

    with pytest.raises(ValueError, match=why):
        read_sanctions([[part.format(broken=broken) for part in spec]])
