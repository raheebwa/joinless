# SPDX-License-Identifier: MIT
"""Reading records and labelled pairs from files, and writing scored pairs out."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from joinless.engine import Decision, ScoredPair
from joinless.engine.io import (
    InputError,
    read_pairs,
    read_records,
    scored_to_dict,
    write_jsonl,
)


def test_json_lines_records_are_read_as_objects_with_blank_lines_skipped(
    tmp_path: Path,
) -> None:
    path = tmp_path / "left.jsonl"
    path.write_text('{"id": 1, "title": "a"}\n\n{"id": "2", "price": 3.5}\n')
    assert read_records(path) == [{"id": 1, "title": "a"}, {"id": "2", "price": 3.5}]


def test_csv_records_keep_every_column_and_empty_cells_become_missing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "right.csv"
    path.write_text("id,title,price\nR1,Varokin cam,12\nR2,,\n", encoding="utf-8")
    assert read_records(path) == [
        {"id": "R1", "title": "Varokin cam", "price": "12"},
        {"id": "R2", "title": None, "price": None},
    ]


def test_a_csv_without_an_id_column_is_refused_with_the_file_named(
    tmp_path: Path,
) -> None:
    path = tmp_path / "noid.csv"
    path.write_text("title\nx\n")
    with pytest.raises(InputError, match="noid.csv.*'id' column"):
        read_records(path)


def test_an_empty_csv_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(InputError, match="'id' column"):
        read_records(path)


def test_a_json_lines_record_without_an_id_is_refused_with_its_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "l.jsonl"
    path.write_text('{"id": 1}\n{"title": "x"}\n')
    with pytest.raises(InputError, match=r"l.jsonl:2: .*'id'"):
        read_records(path)


def test_a_json_lines_line_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    path.write_text("[1, 2]\n")
    with pytest.raises(InputError, match="l.jsonl:1: .*JSON object"):
        read_records(path)


def test_a_json_lines_line_that_is_not_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    path.write_text("{oops\n")
    with pytest.raises(InputError, match="l.jsonl:1: not valid JSON"):
        read_records(path)


def test_a_missing_file_is_refused_with_its_path(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="nowhere.jsonl"):
        read_records(tmp_path / "nowhere.jsonl")


def test_labelled_pairs_are_read_from_csv_with_labels_as_integers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "train.csv"
    path.write_text("left_id,right_id,label\nL1,R1,1\nL1,R2,0\nL2,R2,true\n")
    assert read_pairs(path, labelled=True) == [
        ("L1", "R1", 1),
        ("L1", "R2", 0),
        ("L2", "R2", 1),
    ]


def test_labelled_pairs_are_read_from_json_lines(tmp_path: Path) -> None:
    path = tmp_path / "valid.jsonl"
    path.write_text(
        '{"left_id": "L1", "right_id": 7, "label": true}\n'
        '{"left_id": "L2", "right_id": 8, "label": 0}\n'
    )
    assert read_pairs(path, labelled=True) == [("L1", 7, 1), ("L2", 8, 0)]


def test_unlabelled_pairs_need_only_the_two_ids(tmp_path: Path) -> None:
    path = tmp_path / "pairs.csv"
    path.write_text("left_id,right_id\nL1,R1\n")
    assert read_pairs(path, labelled=False) == [("L1", "R1")]


def test_a_pair_without_a_label_is_refused_when_labels_are_needed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "train.csv"
    path.write_text("left_id,right_id\nL1,R1\n")
    with pytest.raises(InputError, match=r"train.csv:2: .*'label'"):
        read_pairs(path, labelled=True)


def test_a_label_that_is_neither_true_nor_false_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "train.csv"
    path.write_text("left_id,right_id,label\nL1,R1,maybe\n")
    with pytest.raises(InputError, match="label 'maybe'"):
        read_pairs(path, labelled=True)


def test_a_pair_missing_an_id_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text('{"left_id": "L1"}\n')
    with pytest.raises(InputError, match=r"p.jsonl:1: .*'right_id'"):
        read_pairs(path, labelled=False)


def test_scored_pairs_become_the_documented_output_line() -> None:
    pair = ScoredPair("L1", "R1", 0.5, Decision.UNSURE, True, "between bands")
    assert scored_to_dict(pair) == {
        "left_id": "L1",
        "right_id": "R1",
        "probability": 0.5,
        "decision": "unsure",
        "reason": "between bands",
    }


def test_written_json_lines_read_back_one_object_per_line(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    write_jsonl(path, [{"a": 1}, {"b": "é"}])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [{"a": 1}, {"b": "é"}]
