# SPDX-License-Identifier: MIT
"""Predictions for a finished collection, on invented records and without the rival tools."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("lightgbm")

from test_benchmark import Teller, lines, pairs, write

from evals import answer
from evals.benchmark import read_part
from joinless.engine.pipeline import Engine
from joinless.engine.types import Decision


@pytest.fixture
def out(tmp_path: Path) -> Path:
    """Two domains to answer. Only the first pair of each record is to be judged."""
    rows = [{k: v for k, v in r.items() if k != "label"} for r in pairs("fresh", 20)]
    context = [
        {
            "left_id": rows[i]["left_id"],
            "candidates": [
                {"right_id": r["right_id"], "right": r["right"]}
                for r in rows[i : i + 3]
            ],
        }
        for i in range(0, len(rows), 3)
    ]
    folder = tmp_path / "fresh"
    folder.mkdir()
    for domain in ("companies", "papers"):
        write(folder / "pairs" / f"{domain}.jsonl", rows[::3])
        write(folder / "pairs" / f"{domain}.context.jsonl", context)
    return folder


@pytest.fixture
def models(tmp_path: Path) -> Path:
    """One model that has learned from a reader, and one that has not."""
    write(tmp_path / "toy" / "train.jsonl", pairs("train", 60))
    train = read_part(tmp_path, "toy", "train")
    folder = tmp_path / "models"
    folder.mkdir()
    for domain, reader in (("companies", Teller()), ("papers", None)):
        Engine.fit(
            train.pairs, train.labels, rivals=True, reader=reader,
            read_band=(0.005, 0.995), question="party" if reader else "",
        ).save(folder / f"{domain}.json")  # fmt: skip
    return folder


def made(out: Path, name: str) -> dict[str, Any]:
    path = out / "predictions" / f"{name}.made.json"
    found: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return found


def test_each_pair_is_judged_among_all_candidates_of_its_record(
    out: Path, models: Path
) -> None:
    assert answer.main(["--out", str(out), "--models", str(models)]) == 0
    engine = Engine.load(models / "papers.json")
    offered = answer.read_offered(out, "papers")
    assert len(offered.pairs) == 60
    among_rivals = [link.decision for link in engine.score_pairs(offered.pairs)][::3]
    for system in ("joinless", "joinless-fast"):
        rows = lines(out / "predictions" / f"{system}-papers.jsonl")
        asked = [p["pair_id"] for p in lines(out / "pairs" / "papers.jsonl")]
        assert [row["pair_id"] for row in rows] == asked
        assert [row["match"] for row in rows] == [
            d is Decision.MATCH for d in among_rivals
        ]
        assert [row["unsure"] for row in rows] == [
            d is Decision.UNSURE for d in among_rivals
        ]
        assert made(out, f"{system}-papers")["model_sha256"]


def test_what_the_reader_has_not_read_is_named_and_a_margin_is_asked_for_once(
    out: Path, models: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ["--out", str(out), "--models", str(models)]
    wanted, margins = tmp_path / "wanted.json", tmp_path / "margins.jsonl"
    answer.main([*run, "--margins", str(margins), "--wanted", str(wanted)])
    names = json.loads(wanted.read_text(encoding="utf-8"))
    assert list(names) == ["fresh-companies/context"]
    unread = made(out, "joinless-companies")["doubtful_pairs_not_read"]
    assert unread == len(names["fresh-companies/context"]) > 0
    assert made(out, "joinless-fast-companies")["doubtful_pairs_not_read"] == 0
    fast = (out / "predictions" / "joinless-fast-companies.jsonl").read_text()

    questions = []

    def fake(path: Path, question: str, say: Any) -> Teller:
        questions.append(question)
        say("opened")
        return Teller()

    monkeypatch.setattr("joinless.engine.reading.open_reader", fake)
    for _ in range(2):
        answer.main([*run, "--margins", str(margins), "--reader", "r"])
        assert made(out, "joinless-companies")["doubtful_pairs_not_read"] == 0
    assert questions == ["party"]
    assert len(lines(margins)) == unread
    path = out / "predictions" / "joinless-fast-companies.jsonl"
    assert path.read_text() == fast


def test_a_second_folder_of_models_answers_under_its_own_name(
    out: Path, models: Path
) -> None:
    run = ["--out", str(out), "--models", str(models), "--name", "careful"]

    assert answer.main(run) == 0

    names = {path.name for path in (out / "predictions").glob("*-papers.jsonl")}
    assert names == {"careful-papers.jsonl", "careful-fast-papers.jsonl"}


def test_a_domain_without_a_model_is_refused_before_anything_is_answered(
    out: Path, models: Path
) -> None:
    (models / "papers.json").unlink()
    with pytest.raises(SystemExit, match="holds no model for papers"):
        answer.main(["--out", str(out), "--models", str(models)])
    assert not (out / "predictions").exists()


class Tool:
    """Stands in for a rival: links what its set-up says, and keeps what it was given."""

    def __init__(self) -> None:
        self.given: list[tuple[Any, Any, Any]] = []

    def run(self, schema: Any, train: Any, asked: Any, log: Any) -> dict[str, Any]:
        self.given.append((schema, train, asked))
        good = "everything" in schema["long"]
        found = {
            "a": {"threshold": 0.5, "train_f1": 0.2, "answers": [False] * len(asked)},
            "b": {
                "threshold": 0.6,
                "train_f1": 0.3 + good,
                "answers": [good] * len(asked),
            },
        }
        for name, each in found.items():
            log(name, each, 1.0)
        return found


def best(setups: dict[str, Any]) -> str:
    return max(setups, key=lambda name: setups[name]["train_f1"])


def test_rivals_are_fitted_on_the_training_pairs_and_never_see_a_label_to_guess(
    out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = Tool()
    stub = SimpleNamespace(run_splink=tool.run, run_dedupe=tool.run, best_setup=best)
    monkeypatch.setitem(sys.modules, "evals.rivals", stub)
    monkeypatch.setattr(answer, "version", lambda name: "1")
    rows = pairs("train", 30)
    for row in rows:
        row["right"] = {**row["right"], "former names": "OSTREL " * 200}
    for domain in ("companies", "papers"):
        write(tmp_path / f"history-{domain}" / "train.jsonl", rows)
    run = ["--out", str(out), "--rivals", str(tmp_path), "--tool", "splink"]
    assert answer.main(run) == 0
    assert len(tool.given) == 4  # two domains, with and without what one list alone has
    _, train, asked = tool.given[1]
    assert [row["label"] for row in train] == [row["label"] for row in rows]
    assert not any("label" in pair for pair in asked)
    assert "OSTREL" in train[0]["right"]["everything"]
    assert max(len(text) for row in train for text in row["right"].values()) == 400
    predicted = lines(out / "predictions" / "splink-companies.jsonl")
    assert {row["match"] for row in predicted} == {1}
    assert made(out, "splink-companies")["setup"] == "b, and all columns as one"
    assert made(out, "splink-companies")["threshold"] == 0.6
    assert not (out / "predictions" / "dedupe-companies.jsonl").exists()


def test_records_with_an_added_match_count_for_as_many_as_there_would_have_been() -> (
    None
):
    def row(left: str, label: int, added: bool = False) -> dict[str, Any]:
        return {"left_id": left, "label": label, **({"added": True} if added else {})}

    rows = [row("a", 1), row("a", 0), row("b", 1, True), row("b", 0, True), row("c", 0)]
    assert [r["weight"] for r in answer.weighed(rows)] == [0.5, 0.5, 0.5, 0.5, 1.0]
    plain: Sequence[dict[str, Any]] = [row("a", 1), row("c", 0)]
    assert {r["weight"] for r in answer.weighed(plain)} == {1.0}
