# SPDX-License-Identifier: MIT
"""``joinless engine fit | link | score``: the matcher from the command line."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from _engine_catalogue import Catalogue, build_catalogue

from joinless.cli import main
from joinless.engine import Matcher


def _jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _pairs_csv(path: Path, pairs: list[tuple[str, str, int]]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["left_id", "right_id", "label"])
        writer.writerows(pairs)
    return path


@pytest.fixture(scope="module")
def catalogue() -> Catalogue:
    return build_catalogue(n_families=30)


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory, catalogue: Catalogue) -> Path:
    root = tmp_path_factory.mktemp("engine-cli")
    _jsonl(root / "left.jsonl", catalogue.left)
    # The right side goes in as CSV, so both record formats are exercised.
    with (root / "right.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(catalogue.right[0]))
        writer.writeheader()
        writer.writerows(catalogue.right)
    _pairs_csv(root / "train.csv", catalogue.train)
    _pairs_csv(root / "valid.csv", catalogue.valid)
    _pairs_csv(root / "test.csv", catalogue.test)
    return root


@pytest.fixture(scope="module")
def model(files: Path) -> Path:
    out = files / "model.jl"
    code = main(
        [
            "engine",
            "fit",
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
            "--train",
            str(files / "train.csv"),
            "--valid",
            str(files / "valid.csv"),
            "--out",
            str(out),
            "--target-precision",
            "0.95",
        ]
    )
    assert code == 0
    return out


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_fit_writes_a_model_that_loads_and_reports_its_thresholds(
    model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    matcher = Matcher.load(model)
    assert matcher.thresholds.target_precision == 0.95
    assert [f.name for f in matcher.schema.fields]


def test_fit_prints_the_fields_it_compares_and_the_fitted_bands(
    files: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps([{"name": "title", "kind": "name"}]))
    code = main(
        [
            "engine",
            "fit",
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
            "--train",
            str(files / "train.csv"),
            "--valid",
            str(files / "valid.csv"),
            "--schema",
            str(schema),
            "--out",
            str(tmp_path / "m.jl"),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "title (name)" in out
    assert "price" not in out
    assert "t_lo" in out and "t_hi" in out
    assert [f.name for f in Matcher.load(tmp_path / "m.jl").schema.fields] == ["title"]


def test_link_writes_one_line_per_answered_pair_with_the_documented_fields(
    files: Path, model: Path, catalogue: Catalogue
) -> None:
    out = files / "links.jsonl"
    code = main(
        [
            "engine",
            "link",
            "--model",
            str(model),
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
            "--one-to-one",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    rows = _read_jsonl(out)
    assert rows
    assert set(rows[0]) == {"left_id", "right_id", "probability", "decision", "reason"}
    kept = [r for r in rows if r["decision"] != "non-match"]
    lefts = [r["left_id"] for r in kept]
    rights = [r["right_id"] for r in kept]
    assert len(lefts) == len(set(lefts)) and len(rights) == len(set(rights))
    matched = {(r["left_id"], r["right_id"]) for r in rows if r["decision"] == "match"}
    assert len(matched & set(catalogue.matches)) >= 0.8 * len(catalogue.matches)


def test_link_without_one_to_one_may_keep_several_links_per_record(
    files: Path, model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "engine",
            "link",
            "--model",
            str(model),
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    rows = [json.loads(line) for line in captured.out.splitlines()]
    assert not any("one-to-one" in str(r["reason"]) for r in rows)
    assert "pair(s)" in captured.err


def test_score_answers_every_given_pair_in_order(
    files: Path, model: Path, catalogue: Catalogue
) -> None:
    out = files / "scores.jsonl"
    code = main(
        [
            "engine",
            "score",
            "--model",
            str(model),
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
            "--pairs",
            str(files / "test.csv"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    rows = _read_jsonl(out)
    assert [(r["left_id"], r["right_id"]) for r in rows] == [
        (lid, rid) for lid, rid, _ in catalogue.test
    ]
    assert all(0.0 <= float(str(r["probability"])) <= 1.0 for r in rows)


def test_a_pair_naming_an_unknown_record_fails_with_the_id_and_no_output(
    files: Path, model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pairs = tmp_path / "bad.csv"
    pairs.write_text("left_id,right_id\nL0,NOPE\n")
    out = tmp_path / "out.jsonl"
    code = main(
        [
            "engine",
            "score",
            "--model",
            str(model),
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
            "--pairs",
            str(pairs),
            "--out",
            str(out),
        ]
    )
    assert code == 1
    assert "NOPE" in capsys.readouterr().err
    assert not out.exists()


def test_a_file_that_is_not_a_model_is_refused(
    files: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = tmp_path / "fake.jl"
    fake.write_bytes(b"\x80\x05N.")  # a pickle of None
    code = main(
        [
            "engine",
            "link",
            "--model",
            str(fake),
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
        ]
    )
    assert code == 1
    assert "not a saved joinless matcher" in capsys.readouterr().err


def test_a_missing_model_file_is_refused_with_its_path(
    files: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "engine",
            "link",
            "--model",
            str(tmp_path / "absent.jl"),
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
        ]
    )
    assert code == 1
    assert "absent.jl" in capsys.readouterr().err


def test_fit_refuses_pairs_without_both_answers(
    files: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    only_matches = _pairs_csv(tmp_path / "pos.csv", [("L0", "R0", 1)])
    code = main(
        [
            "engine",
            "fit",
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
            "--train",
            str(only_matches),
            "--valid",
            str(files / "valid.csv"),
            "--out",
            str(tmp_path / "m.jl"),
        ]
    )
    assert code == 1
    assert "both matches and non-matches" in capsys.readouterr().err
    assert not (tmp_path / "m.jl").exists()


@pytest.mark.parametrize(
    "schema_text",
    [
        "{not json",
        json.dumps({"name": "title"}),
        json.dumps([{"kind": "name"}]),
        json.dumps([{"name": "title", "kind": "colour"}]),
    ],
)
def test_a_malformed_schema_file_is_refused(
    files: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], schema_text: str
) -> None:
    schema = tmp_path / "schema.json"
    schema.write_text(schema_text)
    code = main(
        [
            "engine",
            "fit",
            "--left",
            str(files / "left.jsonl"),
            "--right",
            str(files / "right.csv"),
            "--train",
            str(files / "train.csv"),
            "--valid",
            str(files / "valid.csv"),
            "--schema",
            str(schema),
            "--out",
            str(tmp_path / "m.jl"),
        ]
    )
    assert code == 1
    assert "schema" in capsys.readouterr().err


def test_the_engine_command_without_a_subcommand_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["engine"])
    assert exc.value.code == 2
