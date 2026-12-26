# SPDX-License-Identifier: MIT
"""Scorer tests on a tiny synthetic vault."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scorer import core
from scorer.__main__ import main

BENCH = "toy"
LABELS = [1, 0, 1, 0, 0, 1]  # toy-test-0 .. toy-test-5


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data, vault = tmp_path / "data", tmp_path / "vault"
    ids = [f"{BENCH}-test-{i}" for i in range(len(LABELS))]
    _write(
        data / BENCH / "test.jsonl",
        [
            {"pair_id": p, "left_id": str(i), "right_id": str(i)}
            for i, p in enumerate(ids)
        ],
    )
    _write(
        vault / BENCH / "test_labels.jsonl",
        [{"pair_id": p, "label": y} for p, y in zip(ids, LABELS, strict=True)],
    )
    (vault / BENCH / "subsets").mkdir()
    (vault / BENCH / "subsets" / "half.txt").write_text("\n".join(ids[:3]) + "\n")
    monkeypatch.setenv("JL_DATA", str(data))
    monkeypatch.setenv("JL_VAULT", str(vault))
    monkeypatch.setenv("JL_LEDGER", str(tmp_path / "ledger.jsonl"))
    return tmp_path


def _preds(
    env: Path,
    labels: list[int],
    decisions: list[str] | None = None,
    name: str = "p.jsonl",
) -> Path:
    rows = []
    for i, y in enumerate(labels):
        row: dict = {"pair_id": f"{BENCH}-test-{i}", "label": y}
        if decisions:
            row["decision"] = decisions[i]
        rows.append(row)
    return _write(env / name, rows)


def _ledger(env: Path) -> list[dict]:
    path = env / "ledger.jsonl"
    return (
        [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    )


def test_perfect_submission_scores_100_and_is_recorded(env: Path) -> None:
    entry = core.submit(BENCH, _preds(env, LABELS), "perfect", "abc123")
    assert entry["metrics"]["full"] == {
        "n": 6,
        "precision": 100.0,
        "recall": 100.0,
        "f1": 100.0,
    }
    assert entry["metrics"]["subsets"]["half"]["n"] == 3
    assert "decisions" not in entry["metrics"]
    (logged,) = _ledger(env)
    assert logged["engine_commit"] == "abc123" and logged["note"] == "perfect"
    assert len(logged["predictions_sha256"]) == 64


def test_metrics_values(env: Path) -> None:
    # gold 1 0 1 0 0 1 ; pred 1 1 0 0 0 1 -> tp 2, fp 1, fn 1
    m = core.submit(BENCH, _preds(env, [1, 1, 0, 0, 0, 1]), "x", None)["metrics"]
    assert m["full"] == {"n": 6, "precision": 66.67, "recall": 66.67, "f1": 66.67}
    # subset = first three: gold 1 0 1, pred 1 1 0 -> tp 1 fp 1 fn 1
    assert m["subsets"]["half"]["f1"] == 50.0


def test_decisions(env: Path) -> None:
    decisions = ["match", "unsure", "unsure", "non-match", "non-match", "match"]
    m = core.submit(BENCH, _preds(env, [1, 1, 0, 0, 0, 1], decisions), "d", None)[
        "metrics"
    ]
    d = m["decisions"]
    assert d["unsure_share"] == 33.33
    assert d["answered"] == {"n": 4, "precision": 100.0, "recall": 100.0, "f1": 100.0}
    assert d["errors_per_1000_answered"] == 0.0


def test_all_unsure(env: Path) -> None:
    m = core.submit(BENCH, _preds(env, [0] * 6, ["unsure"] * 6), "u", None)["metrics"]
    assert m["decisions"]["errors_per_1000_answered"] is None
    assert m["full"]["f1"] == 0.0


@pytest.mark.parametrize(
    "rows",
    [
        [{"pair_id": f"{BENCH}-test-{i}", "label": 0} for i in range(5)],  # missing one
        [{"pair_id": f"{BENCH}-test-{i}", "label": 0} for i in range(6)]
        + [{"pair_id": f"{BENCH}-test-0", "label": 0}],  # duplicate
        [{"pair_id": f"{BENCH}-test-{i}", "label": 0} for i in range(6)]
        + [{"pair_id": "other", "label": 0}],  # extra
        [
            {"pair_id": f"{BENCH}-test-{i}", "label": 2 if i == 0 else 0}
            for i in range(6)
        ],
        [{"pair_id": f"{BENCH}-test-{i}", "label": True} for i in range(6)],
        [
            {"pair_id": f"{BENCH}-test-{i}", "label": 1, "decision": "non-match"}
            for i in range(6)
        ],  # contradiction
        [
            {
                "pair_id": f"{BENCH}-test-{i}",
                "label": 0,
                **({"decision": "unsure"} if i else {}),
            }
            for i in range(6)
        ],  # decision on some lines only
        [
            {"pair_id": f"{BENCH}-test-{i}", "label": 0, "decision": "maybe"}
            for i in range(6)
        ],
        [
            {"pair_id": f"{BENCH}-test-{i}", "label": 0, "probability": 1.5}
            for i in range(6)
        ],
    ],
)
def test_refuses_and_records_nothing(env: Path, rows: list[dict]) -> None:
    path = _write(env / "bad.jsonl", rows)
    with pytest.raises(core.Refused):
        core.submit(BENCH, path, "bad", None)
    assert _ledger(env) == []


def test_refuses_non_json_and_empty_note_and_unknown_bench(env: Path) -> None:
    bad = env / "bad.jsonl"
    bad.write_text("not json\n")
    with pytest.raises(core.Refused):
        core.submit(BENCH, bad, "x", None)
    with pytest.raises(core.Refused):
        core.submit(BENCH, _preds(env, LABELS), "  ", None)
    with pytest.raises(core.Refused):
        core.submit("nope", _preds(env, LABELS), "x", None)
    assert _ledger(env) == []


def test_ledger_is_append_only(env: Path) -> None:
    p = _preds(env, LABELS)
    core.submit(BENCH, p, "one", None)
    core.submit(BENCH, p, "two", None)
    assert [e["note"] for e in _ledger(env)] == ["one", "two"]
    assert core.ledger_counts() == {BENCH: 2}


def test_cli_check_does_not_record(
    env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check", BENCH, str(_preds(env, LABELS))]) == 0
    assert "not scored" in capsys.readouterr().out
    assert _ledger(env) == []
    assert main(["check", BENCH, str(env / "missing.jsonl")]) == 2


def test_cli_submit_and_status(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(
            [
                "submit",
                BENCH,
                str(_preds(env, LABELS)),
                "--note",
                "cli",
                "--engine-commit",
                "deadbeef",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert json.loads(out)["metrics"]["full"]["f1"] == 100.0
    assert main(["status"]) == 0
    assert f"{BENCH}\tsubmissions=1" in capsys.readouterr().out


def test_scorer_never_imports_joinless() -> None:
    root = Path(core.__file__).parent
    for py in root.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(import|from)\s+joinless\b", text, re.MULTILINE), py
        assert text.startswith("# SPDX-License-Identifier: MIT"), py
