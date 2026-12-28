# SPDX-License-Identifier: MIT
"""The ready-made models: written, usable, and judged as if no match had been added."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lightgbm")

from test_benchmark import Teller, pairs, write

from evals import starters
from evals.benchmark import Part
from joinless.engine.pipeline import Engine
from joinless.engine.types import Decision, Link, Row


@pytest.fixture
def data(tmp_path: Path) -> Path:
    for domain in starters.QUESTIONS:
        for split, size in (("train", 60), ("valid", 40)):
            rows = pairs(split, size)
            for row in rows[: len(rows) // 2] if domain == "products" else ():
                row["added"] = True
            write(tmp_path / f"history-{domain}" / f"{split}.jsonl", rows)
    return tmp_path


def run(data: Path, *more: str) -> None:
    where = ["--data", str(data), "--margins", str(data / "margins.jsonl")]
    assert starters.main([*where, "--out", str(data / "models"), *more]) == 0


def test_a_model_is_written_for_every_domain(
    data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = []

    def fake(path: Path, question: str, say: Any) -> Teller:
        questions.append(question)
        say("opened")
        return Teller()

    monkeypatch.setattr(starters, "open_reader", fake)
    run(data, "--reader", "r")
    assert questions == ["party", "product"]
    said = capsys.readouterr().out
    assert said.count("without the reader: F1") == 6
    assert said.count("with the reader: F1") == 4
    for domain, question in starters.QUESTIONS.items():
        second = Engine.load(data / "models" / f"{domain}.json").second
        assert (second.question if second else None) == question


def test_pairs_the_reader_has_not_seen_are_named(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wanted = data / "wanted.json"
    run(data, "--domain", "companies", "--wanted", str(wanted))
    assert "papers" not in capsys.readouterr().out
    assert "history-companies/valid" in json.loads(wanted.read_text(encoding="utf-8"))


def test_added_matches_count_for_as_many_as_there_would_have_been() -> None:
    def link(left: str, right: str, decision: Decision) -> Link:
        return Link(left, right, 0.5, decision, "")

    match, no, unsure = Decision.MATCH, Decision.NO_MATCH, Decision.UNSURE
    asked = [("a", "1"), ("a", "2"), ("b", "3"), ("c", "4"), ("d", "5"), ("d", "6")]
    part = Part(
        "history-toy",
        "valid",
        [f"{a}{b}" for a, b in asked],
        [(Row(a, {}), Row(b, {})) for a, b in asked],
        [1, 0, 1, 0, 1, 0],
    )
    links = [
        link(*pair, said)
        for pair, said in zip(
            asked, (match, no, no, match, unsure, unsure), strict=True
        )
    ]
    # Records a, b and d have a match, and each stands for half a record.
    assert starters.figures(part, links, 0.5) == (
        "F1 33.3, precision 33.3, recall 33.3, unsure 28.6% of pairs, "
        "per 1,000 records 400 wrong, 200 missed and 200 left to a person"
    )
