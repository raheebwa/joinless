# SPDX-License-Identifier: MIT
"""The benchmark script: answers for the scorer, and a margin asked for only once."""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lightgbm")

from evals import benchmark
from evals.benchmark import Cached, Part
from joinless.engine.pipeline import Pair
from joinless.engine.types import Row

WORDS = [
    "quillon",
    "tanbrook",
    "ferrowick",
    "ostrel",
    "vandry",
    "kelmar",
    "pruett",
    "zorvane",
]


def pairs(prefix: str, records: int, *, one_list: bool = False) -> list[dict[str, Any]]:
    """Each left record with its double and with two others that share a word."""
    draw = random.Random(prefix)
    names = [f"{draw.choice(WORDS)} kettle {draw.randrange(3)}" for _ in range(records)]
    other = "a" if one_list else "b"
    shown = [" ".join(reversed(name.split())) for name in names]
    for i in range(0, records, 5):  # so that some pairs are in doubt
        shown[i] = shown[i].split(" ", 1)[1]
    found = []
    for i, name in enumerate(names):
        for step in (0, 1, 2):
            j = (i + step) % records
            found.append(
                {
                    "pair_id": f"{prefix}{i}-{j}",
                    "left_id": f"{prefix}a{i}",
                    "right_id": f"{prefix}{other}{j}{'x' if one_list else ''}",
                    "left": {"name": name},
                    "right": {"name": shown[j]},
                    "label": int(step == 0),
                }
            )
    return found


def write(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def data(tmp_path: Path) -> Path:
    for bench, test, one_list in (("toy", "toy", False), ("wdc", "wdc-unseen", True)):
        for split, home, size in (
            ("train", bench, 60), ("valid", bench, 40), ("test", test, 20),
        ):  # fmt: skip
            rows = pairs(split, size, one_list=one_list)
            if split == "test":
                rows = [{k: v for k, v in r.items() if k != "label"} for r in rows]
            write(tmp_path / home / f"{split}.jsonl", rows)
    return tmp_path


@pytest.fixture
def run(data: Path) -> Callable[..., list[dict[str, Any]]]:
    def answered(bench: str, *more: str) -> list[dict[str, Any]]:
        out = data / "answers.jsonl"
        where = ["--data", str(data), "--margins", str(data / "margins.jsonl")]
        assert benchmark.main([bench, *where, "--out", str(out), *more]) == 0
        return lines(out)

    return answered


class Teller:
    """Knows the truth, which the pair's identifiers give away."""

    asked = 0

    def margins(self, pairs: Sequence[Pair]) -> list[float]:
        Teller.asked += len(pairs)
        return [
            4.0 if left.id.split("a")[-1] == right.id[:-1].split("a")[-1]
            or left.id.split("a")[-1] == right.id.split("b")[-1] else -4.0
            for left, right in pairs
        ]  # fmt: skip


@pytest.mark.parametrize("more", [(), ("--alone",)])
@pytest.mark.parametrize("bench", ["toy", "wdc-unseen"])
def test_every_test_pair_is_answered_and_most_answers_are_right(
    run: Callable[..., list[dict[str, Any]]],
    capsys: pytest.CaptureFixture[str],
    bench: str,
    more: tuple[str, ...],
) -> None:
    answers = run(bench, *more)
    assert [a["pair_id"] for a in answers] == [p["pair_id"] for p in pairs("test", 20)]
    truth = [p["label"] for p in pairs("test", 20)]
    right = sum(a["match"] == label for a, label in zip(answers, truth, strict=True))
    assert right >= 54
    said = capsys.readouterr().out
    figure = float(said.split("validation F1 ")[1].split(",")[0])
    assert 85 < figure <= 100


def test_a_margin_is_read_once_and_kept(
    run: Callable[..., list[dict[str, Any]]],
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    opened = []

    def fake(path: Path, question: str, say: Callable[[str], None]) -> Teller:
        opened.append((path, question))
        say("opened")
        return Teller()

    monkeypatch.setattr(benchmark, "open_reader", fake)
    monkeypatch.setattr(Teller, "asked", 0)
    more = (
        "--no-validation",
        "--band",
        "0",
        "1",
        "--reader",
        "r",
        "--question",
        "paper",
    )
    first = run("toy", *more)
    assert opened == [(Path("r"), "paper")]
    kept = lines(data / "margins.jsonl")
    assert len(kept) == Teller.asked > 0
    assert {(line["bench"], line["split"]) for line in kept} == {
        ("toy", "train"),
        ("toy", "valid"),
        ("toy", "test"),
    }
    assert run("toy", *more) == first
    assert len(opened) == 1
    said = capsys.readouterr()
    assert "validation" not in said.out
    assert "opened" in said.err


def test_pairs_nobody_read_are_collected(
    run: Callable[..., list[dict[str, Any]]],
    data: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wanted = data / "wanted.json"
    wanted.write_text(json.dumps({"other/test": ["o1"]}), encoding="utf-8")
    more = ("--no-validation", "--band", "0", "1", "--wanted", str(wanted))
    run("toy", *more)
    listed = json.loads(wanted.read_text(encoding="utf-8"))
    assert listed["other/test"] == ["o1"]
    assert len(listed["toy/test"]) == len(set(listed["toy/test"])) > 0
    assert f"'toy/test': {len(listed['toy/test'])}" in capsys.readouterr().out
    run("toy", *more)
    assert json.loads(wanted.read_text(encoding="utf-8")) == listed


def test_two_partners_that_look_the_same_are_unsure(
    data: Path, run: Callable[..., list[dict[str, Any]]]
) -> None:
    both = {"left_id": "q", "left": {"name": "ostrel kettle 777"}}
    alike = {"name": "777 kettle ostrel"}
    twins = [
        {"pair_id": f"t{n}", **both, "right_id": f"r{n}", "right": alike} for n in "12"
    ]
    write(data / "toy" / "test.jsonl", twins)
    assert run("toy", "--no-validation") == [
        {"pair_id": "t1", "match": 0, "unsure": True},
        {"pair_id": "t2", "match": 0, "unsure": True},
    ]


def test_a_pair_with_two_names_is_found_under_either(tmp_path: Path) -> None:
    pair = (Row("a", {"name": "ostrel"}), Row("b", {"name": "ostrel"}))
    parts = [
        Part("wdc", "valid", ["v1"], [pair], [1]),
        Part("wdc-half", "test", ["t1"], [pair], []),
    ]
    cache = tmp_path / "margins.jsonl"
    unread = Cached(cache, parts)
    unread.margins([pair])
    assert unread.wanted == {"wdc/valid": {"v1": None}}
    for bench, name in (("wdc", "v1"), ("wdc-half", "t1")):
        write(cache, [{"bench": bench, "pair_id": name, "margin": 2.5}])
        assert Cached(cache, parts).margins([pair, pair[::-1]]) == [2.5, 2.5]
