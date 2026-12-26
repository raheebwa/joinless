# SPDX-License-Identifier: MIT
"""``joinless engine screen``: one name against local watchlists, from the shell."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _sanctions_fixtures import write_ofac

from joinless.cli import main


def test_screen_prints_the_decision_and_hits_as_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lists = write_ofac(tmp_path / "us-ofac-sdn")
    code = main(
        [
            "engine",
            "screen",
            "--watchlist",
            str(lists),
            "VELLONI, Tarek Omar",
            "--birth-date",
            "1971",
            "--country",
            "Ostrelia",
            "--kind",
            "person",
            "--limit",
            "2",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "match"
    assert out["hits"][0]["entry_id"] == "ofac:101"
    assert len(out["hits"]) <= 2


def test_screen_with_a_missing_watchlist_fails_with_the_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["engine", "screen", "--watchlist", str(tmp_path / "x"), "Name"])
    assert code == 1
    assert "does not exist" in capsys.readouterr().err
