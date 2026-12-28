# SPDX-License-Identifier: MIT
"""The matching engine from the command line: ``fit``, ``link``, ``screen``, ``serve``."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import ClassVar

import pytest

pytest.importorskip("numpy")
pytest.importorskip("lightgbm")

from joinless.cli import main
from joinless.engine import deep
from joinless.engine.types import Row

MAKERS = ("Quillon", "Marrowick", "Zephyrine", "Tanbrook", "Orlesby")
THINGS = ("kettle", "lamp", "radio", "heater", "speaker", "scale", "mixer", "clock")
UN_LIST = """<CONSOLIDATED_LIST><INDIVIDUALS><INDIVIDUAL>
<DATAID>1</DATAID><FIRST_NAME>Zorvane</FIRST_NAME><SECOND_NAME>Quillmarrow</SECOND_NAME>
</INDIVIDUAL></INDIVIDUALS></CONSOLIDATED_LIST>"""


def table(path: Path, *rows: Sequence[object]) -> Path:
    with path.open("w", newline="") as file:
        csv.writer(file).writerows(rows)
    return path


def products() -> list[tuple[str, str]]:
    """Each product as one shop names it, and as another does."""
    names = [(maker, thing) for maker in MAKERS for thing in THINGS]
    return [
        (f"{maker} {thing} model {number}00", f"{thing} {maker} {number}00")
        for number, (maker, thing) in enumerate(names, start=1)
    ]


@pytest.fixture(scope="module")
def lists(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two lists, labelled pairs drawn from them, and the model fitted on those pairs."""
    here = tmp_path_factory.mktemp("lists")
    named = list(enumerate(products()))
    table(here / "left.csv", ["id", "name"], *([f"a{i}", x] for i, (x, _) in named))
    table(here / "right.csv", ["id", "name"], *([f"b{i}", y] for i, (_, y) in named))
    table(
        here / "pairs.csv",
        ["left_id", "left_name", "right_id", "right_name", "label"],
        *(
            [f"a{i}", x, f"b{j}", y, int(i == j)]
            for i, (x, _) in named
            for j, (_, y) in named
            if j in (i, (i + 1) % len(named), (i + 8) % len(named))
        ),
    )
    (here / "un.xml").write_text(UN_LIST)
    assert main(["fit", str(here / "pairs.csv"), "-o", str(here / "model.json")]) == 0
    return here


def test_link_finds_the_same_products_in_two_lists(
    lists: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "links.jsonl"

    code = main(
        ["link", str(lists / "left.csv"), str(lists / "right.csv")]
        + ["--model", str(lists / "model.json"), "-o", str(out)]
    )

    assert code == 0
    links = [json.loads(line) for line in out.read_text().splitlines()]
    matched = [link for link in links if link["decision"] == "match"]
    assert sum(link["left"][1:] == link["right"][1:] for link in matched) >= 36
    assert f"{len(matched)} match" in capsys.readouterr().out


def test_fit_says_what_it_learnt_from_and_where_the_answers_change(
    lists: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = tmp_path / "model.json"

    code = main(
        ["fit", str(lists / "pairs.csv"), "--output", str(model)]
        + ["--precision", "0.9", "--many-to-many"]
    )

    assert code == 0
    assert "120 pairs, 40 of them matches" in capsys.readouterr().out
    assert json.loads(model.read_text())["policy"]["one_to_one"] is False
    earlier = json.loads((lists / "model.json").read_text())
    assert earlier["policy"]["one_to_one"] is True


def test_one_list_is_linked_with_itself(
    lists: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model, out = tmp_path / "model.json", tmp_path / "links.csv"
    left, right = (
        list(csv.reader((lists / f"{side}.csv").open())) for side in ("left", "right")
    )
    both = table(tmp_path / "both.csv", *left, *right[1:])

    assert main(["fit", str(lists / "pairs.csv"), "--one-list", "-o", str(model)]) == 0
    assert "within one list" in capsys.readouterr().out
    assert main(["link", str(both), "--model", str(model), "-o", str(out)]) == 0

    links = list(csv.DictReader(out.open()))
    found = [k for k in links if k["decision"] == "match"]
    assert sum(k["left"][1:] == k["right"][1:] for k in found) >= 36


def test_link_says_how_many_lists_the_model_was_fitted_on(
    lists: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model, rows = tmp_path / "model.json", str(lists / "left.csv")
    main(["fit", str(lists / "pairs.csv"), "--one-list", "-o", str(model)])
    end = ["-o", str(tmp_path / "links.csv")]

    assert main(["link", rows, rows, "--model", str(model), *end]) == 1
    assert "fitted with --one-list: give one list" in capsys.readouterr().err
    assert main(["link", rows, "--model", str(lists / "model.json"), *end]) == 1
    assert "give the second list" in capsys.readouterr().err


class FakeReader:
    """Knows the right answer from the identifiers, whatever it is asked."""

    questions: ClassVar[list[object]] = []

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"no such file: {path}")

    def margins(
        self, pairs: Sequence[tuple[Row, Row]], *, question: object
    ) -> list[float]:
        self.questions.append(question)
        return [4.0 if a.id[1:] == b.id[1:] else -4.0 for a, b in pairs]


@pytest.fixture
def reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(deep, "Reader", FakeReader)
    monkeypatch.setattr(FakeReader, "questions", [])
    file = tmp_path / "reader.safetensors"
    file.touch()
    return file


def test_a_model_fitted_with_a_reader_is_linked_with_it(
    lists: Path, tmp_path: Path, reader: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model, out = str(tmp_path / "model.json"), str(tmp_path / "links.csv")
    fit = ["fit", str(lists / "pairs.csv"), "-o", model, "--reader", str(reader)]

    assert main([*fit, "--question", "party"]) == 0
    said = capsys.readouterr()
    assert "with a reader asked the party question" in said.out
    assert "pairs to read" in said.err

    link = ["link", str(lists / "left.csv"), str(lists / "right.csv")]
    link += ["--model", model, "-o", out]
    assert main([*link, "--reader", str(reader)]) == 0
    assert "pairs to read" in capsys.readouterr().err
    # Nobody has to remember the question: it is asked again as the model was fitted.
    assert set(FakeReader.questions) == {deep.PARTY}

    assert main(link) == 0
    assert "without --reader it answers from its first look" in capsys.readouterr().err


def test_a_model_is_tuned_to_other_pairs(
    lists: Path, tmp_path: Path, reader: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model, read, plain = (str(tmp_path / f"{n}.json") for n in ("model", "read", "no"))
    pairs = str(lists / "pairs.csv")
    asked = ["--reader", str(reader)]

    assert main(["fit", pairs, "-o", model, *asked, "--question", "party"]) == 0
    capsys.readouterr()
    assert main(["tune", model, pairs, "-o", read, *asked, "--precision", "0.9"]) == 0
    assert "tuned on 120 pairs, 40 of them matches" in capsys.readouterr().out
    # The question the model was fitted with is asked again.
    assert set(FakeReader.questions) == {deep.PARTY}

    rarer = ["--many-to-many", "--share", "0.01"]
    assert main(["tune", model, pairs, "-o", plain, *rarer]) == 0
    said = capsys.readouterr()
    assert "many to many" in said.out
    assert "the new model does without one" in said.err
    before, after = (json.loads(Path(f).read_text()) for f in (model, plain))
    assert before["model"] == after["model"]
    assert "second" not in after
    assert main(["tune", plain, pairs, "-o", read]) == 0
    assert capsys.readouterr().err == ""


def test_a_reader_is_refused_where_it_cannot_be_used(
    lists: Path, tmp_path: Path, reader: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = ["-o", str(tmp_path / "out.csv")]
    plain = ["link", str(lists / "left.csv"), str(lists / "right.csv"), *out]
    plain += ["--model", str(lists / "model.json"), "--reader", str(reader)]
    for argv, why in (
        (plain, "fitted without a reader"),
        (
            ["fit", str(lists / "pairs.csv"), "--question", "paper", *out],
            "--reader too",
        ),
        (["serve", "--reader", str(reader)], "a reader needs the model"),
        (["fit", str(lists / "pairs.csv"), "--reader", "gone", *out], "no such file"),
    ):
        assert main(argv) == 1
        assert why in capsys.readouterr().err


def test_screen_shows_who_the_party_may_be_and_why(
    lists: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["screen", "Quillmarrow, Zorvane", "--kind", "person", "--birth", "1960"]
        + ["--country", "FR", "--alias", "Zorvane Q", "--identifier", "X1"]
        + ["--sanctions", "un", str(lists / "un.xml")]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Zorvane Quillmarrow" in out
    assert 'name compared with "Zorvane Quillmarrow"' in out


def test_screen_says_that_finding_nobody_is_not_a_clearance(
    lists: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["screen", "Wexley Plumbottom", "--sanctions", "un", str(lists / "un.xml")]
    )

    assert code == 0
    assert "not legal clearance" in capsys.readouterr().out


def test_screen_warns_about_a_name_it_cannot_compare(
    lists: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["screen", "Βέξλι", "--sanctions", "un", str(lists / "un.xml")])

    assert code == 0
    assert "warning: Greek letters cannot be put into Latin" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        (["link", "{0}/left.csv", "{0}/gone.csv", "--model", "{0}/model.json"], "gone"),
        (
            ["link", "{0}/bad.csv", "{0}/left.csv", "--model", "{0}/model.json"],
            "csv:2:",
        ),
        (["link", "{0}/left.csv", "{0}/left.csv", "--model", "{0}/un.xml"], "un.xml: "),
        (["fit", "{0}/left.csv"], "left.csv:2: the label must be 0 or 1"),
    ],
)
def test_a_file_that_cannot_be_used_is_named_and_nothing_is_written(
    lists: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    why: str,
) -> None:
    (lists / "bad.csv").write_text("id,name\n1\n")
    out = tmp_path / "out.jsonl"

    code = main([part.format(lists) for part in argv] + ["-o", str(out)])

    assert code == 1
    assert why in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "argv",
    [
        ["link", "in.csv", "other.csv", "--model", "model.json", "-o", "in.csv"],
        ["link", "in.csv", "other.csv", "--model", "model.json", "-o", "./other.csv"],
        ["link", "in.csv", "other.csv", "--model", "model.json", "-o", "alias.csv"],
        ["fit", "in.csv", "-o", "in.csv"],
        ["tune", "model.json", "in.csv", "-o", "model.json"],
        ["resolve", "--left", "in.csv", "--right", "other.csv", "--output", "in.csv"],
    ],
)
def test_an_input_is_never_replaced_by_the_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("in.csv", "other.csv", "model.json"):
        Path(name).write_text(name)
    Path("alias.csv").symlink_to("in.csv")

    assert main(argv) == 1

    assert f"{Path(argv[-1])} is also an input" in capsys.readouterr().err
    for name in ("in.csv", "other.csv", "model.json"):
        assert Path(name).read_text() == name


def test_link_told_to_stop_leaves_nothing_of_the_lists_behind(
    lists: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    long = [[f"c{i}", f"{MAKERS[i % 5]} {THINGS[i % 8]} {i}"] for i in range(20_000)]
    table(tmp_path / "long.csv", ["id", "name"], *long)
    scratch, out = tmp_path / "scratch", tmp_path / "out"
    scratch.mkdir()
    out.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    before = signal.getsignal(signal.SIGTERM)
    seen: list[str] = []

    def stop_once_it_is_under_way() -> None:
        while not [*scratch.glob("joinless-*/*")]:
            time.sleep(0.01)
        seen.extend(path.name for path in out.iterdir())
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=stop_once_it_is_under_way, daemon=True).start()
    code = main(
        ["link", str(tmp_path / "long.csv"), str(tmp_path / "long.csv")]
        + ["--model", str(lists / "model.json"), "-o", str(out / "links.csv")]
    )

    assert code == 130
    assert seen == ["links.csv.partial"]
    assert not [*scratch.iterdir(), *out.iterdir()]
    assert "stopped before it was done" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGTERM) is before


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        ([], "nothing to serve"),
        (
            ["--model", "{0}/model.json", "--list", "{0}/misnamed.csv"],
            "has no column 'name'",
        ),
        (["--host", "0.0.0.0", "--sanctions", "un", "{0}/un.xml"], "needs a token"),
        (["--port", "70000", "--sanctions", "un", "{0}/un.xml"], "port must be"),
    ],
)
def test_serve_refuses_to_start_rather_than_start_unsafe_or_useless(
    lists: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    why: str,
) -> None:
    monkeypatch.delenv("JOINLESS_TOKEN", raising=False)
    table(lists / "misnamed.csv", ["id", "title"], ["b1", "Quillon kettle"])

    assert main(["serve", *(part.format(lists) for part in argv)]) == 1
    assert why in capsys.readouterr().err


@pytest.fixture
def _signals_restored() -> Iterator[None]:
    before = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, before)


@pytest.mark.usefixtures("_signals_restored")
def test_serve_answers_until_it_is_told_to_stop(
    lists: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from joinless.engine.server import Server

    monkeypatch.setenv("JOINLESS_TOKEN", "sesame")
    ports: list[int] = []
    bind = Server.server_bind

    def noted(server: Server) -> None:
        bind(server)
        ports.append(server.server_port)

    monkeypatch.setattr(Server, "server_bind", noted)
    answers: list[dict[str, object]] = []

    def ask_then_stop() -> None:
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{ports[0]}/match",
                b'{"id": "q", "name": "Quillon kettle model 100"}',
                {"Authorization": "Bearer sesame"},
            )
            with urllib.request.urlopen(request, timeout=20) as answer:
                answers.append(json.load(answer))
        finally:
            os.kill(os.getpid(), signal.SIGTERM)

    real = Server.serve_forever

    def serving(server: Server) -> None:
        threading.Thread(target=ask_then_stop).start()
        real(server)

    monkeypatch.setattr(Server, "serve_forever", serving)
    code = main(
        ["serve", "--port", "0", "--model", str(lists / "model.json")]
        + ["--list", str(lists / "right.csv")]
        + ["--sanctions", "un", str(lists / "un.xml")]
    )

    assert code == 0
    [answer] = answers
    links = answer["links"]
    assert isinstance(links, list)
    assert links[0]["right"] == "b0"
    out = capsys.readouterr().out
    assert f"/link, /match, /screen on http://127.0.0.1:{ports[0]}" in out


def test_the_command_line_loads_nothing_the_engine_needs_until_it_is_asked_to() -> None:
    probe = (
        "import sys; from joinless.cli import main; main(['doctor']);"
        "sys.exit(any(m == 'numpy' or m.startswith('joinless.engine') for m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr


def test_a_base_install_is_told_which_extra_to_add(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delitem(sys.modules, "joinless.engine.pipeline", raising=False)
    monkeypatch.setitem(sys.modules, "numpy", None)

    code = main(["link", "a.csv", "b.csv", "--model", "m.json", "-o", "o.csv"])

    assert code == 1
    err = capsys.readouterr().err
    assert "`joinless link` needs numpy" in err
    assert "pip install 'joinless[engine]'" in err
