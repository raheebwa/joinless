# SPDX-License-Identifier: MIT
"""The sealed scorer: counts only, every pair answered, and a budget that runs out."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from evals import scorer

LABELS = {"a": 1, "b": 1, "c": 0, "d": 0}


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "toy.json").write_text(json.dumps(LABELS), encoding="utf-8")
    return tmp_path


def submit(
    vault: Path, monkeypatch: pytest.MonkeyPatch, answers: dict[str, int]
) -> None:
    lines = "\n".join(
        json.dumps({"pair_id": k, "match": v}) for k, v in answers.items()
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(lines))
    scorer.main([str(vault), "toy", "a note"])


def test_f1_counts_wrong_and_missed_links() -> None:
    result = scorer.score(LABELS, {"a": (1, 0), "b": (0, 1), "c": (1, 0), "d": (0, 0)})
    assert (result["precision"], result["recall"], result["f1"]) == (50.0, 50.0, 50.0)
    assert result["unsure"] == 1


def test_leaving_a_pair_unanswered_is_refused() -> None:
    with pytest.raises(SystemExit, match="1 pair"):
        scorer.score(LABELS, {"a": (1, 0), "b": (1, 0), "c": (0, 0)})


def test_a_reply_never_says_which_pairs_were_wrong(
    vault: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    submit(vault, monkeypatch, {"a": 1, "b": 0, "c": 0, "d": 0})
    assert "pair_id" not in capsys.readouterr().out


def test_attempts_are_logged_and_run_out(
    vault: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = {"a": 1, "b": 1, "c": 0, "d": 0}
    for _ in range(scorer.BUDGET):
        submit(vault, monkeypatch, answers)
    with pytest.raises(SystemExit, match="budget"):
        submit(vault, monkeypatch, answers)
    logged = (vault / "submissions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(logged) == scorer.BUDGET
