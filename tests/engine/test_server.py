# SPDX-License-Identifier: MIT
"""The server a company runs itself: what it answers, refuses, and never writes down."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import pytest

pytest.importorskip("numpy")

from joinless.engine import server as server_module
from joinless.engine.compare import Field, Role, Schema
from joinless.engine.decide import Policy
from joinless.engine.model import Calibration, Tree, TreeModel
from joinless.engine.pipeline import Engine
from joinless.engine.sanctions import Birth, Kind, ListedName, ListedParty
from joinless.engine.second import SecondLook
from joinless.engine.server import Server, Service
from joinless.engine.types import Row

STOCK = [
    Row("b1", {"title": "Quillon clear hard shell case"}),
    Row("b2", {"title": "Marrowick built in oven"}),
    Row("b3", {"title": "Zephyrine memory kit 16"}),
]
LISTED = [
    ListedParty(
        "TEST",
        "t1",
        Kind.PERSON,
        (ListedName("Orvel Bertovich Tanzimov"), ListedName("Orvel the Miller")),
        (Birth(1963, 1963, 8, 20),),
        ("RU",),
    )
]
SECRET = "Quillon-Confidential"


def engine() -> Engine:
    """Judges by shared title words alone: over 90 is a match, over 60 is unsure."""
    model = TreeModel(
        ["title: same words in any order"],
        [
            Tree(
                feature=[0, 0],
                threshold=[60.0, 90.0],
                nan_left=[True, True],
                left=[~0, ~1],
                right=[1, ~2],
                value=[0.05, 0.6, 0.97],
            )
        ],
        Calibration([0.0, 1.0], [0.0, 1.0]),
    )
    schema = Schema((Field("name", "title", Role.TITLE),))
    return Engine(schema, model, Policy(match_at=0.9, unsure_from=0.5))


Ask = Callable[..., tuple[int, Any]]


@contextmanager
def running(server: Server) -> Iterator[Ask]:
    thread = threading.Thread(target=server.serve_forever, args=(0.01,))
    thread.start()

    def ask(
        method: str, path: str, body: object = None, **headers: str
    ) -> tuple[int, Any]:
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.server_port, timeout=20
        )
        try:
            sent = body if isinstance(body, bytes) else json.dumps(body).encode()
            connection.request(method, path, sent, headers)
            answer = connection.getresponse()
            assert answer.headers["Content-Type"] == "application/json"
            return answer.status, json.loads(answer.read())
        finally:
            connection.close()

    try:
        yield ask
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.fixture
def ask() -> Iterator[Ask]:
    service = Service(engine(), STOCK, LISTED)
    with running(Server(("127.0.0.1", 0), service)) as ask:
        yield ask


def raw(port: int, request: bytes) -> bytes:
    """Send bytes no client library would, and read until the server hangs up."""
    with socket.create_connection(("127.0.0.1", port), timeout=20) as connection:
        connection.sendall(request)
        connection.shutdown(socket.SHUT_WR)
        return b"".join(iter(lambda: connection.recv(65536), b""))


# --- what it answers ----------------------------------------------------------


def test_health_says_which_endpoints_were_given_what_they_need() -> None:
    with running(Server(("127.0.0.1", 0), Service(listed=LISTED))) as ask:
        assert ask("GET", "/health") == (
            200,
            {"status": "ok", "endpoints": ["/screen"]},
        )
        status, answer = ask("POST", "/link", {"left": [], "right": []})

    assert status == 404
    assert "/screen" in answer["error"]


def test_a_server_given_nothing_to_serve_is_refused() -> None:
    with pytest.raises(ValueError, match="nothing to serve"):
        Service()


def test_a_list_without_a_model_to_judge_it_is_refused() -> None:
    with pytest.raises(ValueError, match="needs a model"):
        Service(rows=STOCK, listed=LISTED)


def test_link_answers_with_the_links_between_two_lists(ask: Ask) -> None:
    status, answer = ask(
        "POST",
        "/link",
        {
            "left": [{"id": 1, "name": "clear Quillon hard shell case"}],
            "right": [
                {"id": "x", "title": "Quillon clear hard shell case"},
                {"id": "y", "title": "Marrowick oven", "price": None},
            ],
        },
    )

    assert status == 200
    [link] = answer["links"]
    assert (link["left"], link["right"], link["decision"]) == ("1", "x", "match")
    assert link["probability"] == pytest.approx(0.97)
    assert link["reason"]
    assert link["evidence"] == {"title: same words in any order": 100.0}


def test_a_model_of_one_list_links_the_rows_of_one_list() -> None:
    judge = engine()
    schema = Schema((Field("title", "title", Role.TITLE),), one_list=True)
    service = Service(Engine(schema, judge.model, judge.policy), STOCK)
    rows = [
        {"id": 1, "title": "clear Quillon hard shell case"},
        {"id": 2, "title": "Marrowick built in oven"},
        {"id": 3, "title": "Quillon clear hard shell case"},
    ]
    with running(Server(("127.0.0.1", 0), service)) as ask:
        status, answer = ask("POST", "/link", {"left": rows})
        assert status == 200
        [link] = answer["links"]
        assert (link["left"], link["right"], link["decision"]) == ("1", "3", "match")

        status, answer = ask("POST", "/link", {"left": rows, "right": rows})
        assert (status, answer) == (400, {"error": "unknown field 'right'"})

        # The listed row with the same identifier is the record itself, not its double.
        row = {"id": "b2", "title": "Marrowick built in oven"}
        assert ask("POST", "/match", row) == (200, {"links": []})
        assert ask("POST", "/match", {**row, "id": "n"})[1]["links"][0]["right"] == "b2"


def test_a_reader_is_asked_by_both_link_and_match() -> None:
    judge = engine()
    # The reader alone decides, on every pair that shares a word or two.
    second = SecondLook((0, 1, 0, 0, 0, 0, 0, 0, 0), Policy(0.5, 0.5), (0.0, 1.0), 4)
    asked: list[tuple[str, str]] = []

    class Contrary:
        def margins(self, pairs: Sequence[tuple[Row, Row]]) -> list[float]:
            asked.extend((left.id, right.id) for left, right in pairs)
            return [9.0 if right.id == "b2" else -9.0 for _, right in pairs]

    service = Service(
        Engine(judge.schema, judge.model, judge.policy, second),
        STOCK,
        reader=Contrary(),
    )
    row = {"id": "q", "name": "Quillon clear hard oven"}
    stock = [{"id": r.id, **r.fields} for r in STOCK]
    with running(Server(("127.0.0.1", 0), service)) as ask:
        _, matched = ask("POST", "/match", row)
        _, linked = ask("POST", "/link", {"left": [row], "right": stock})

    assert [k["right"] for k in matched["links"]] == ["b2"]
    assert [k["right"] for k in linked["links"]] == ["b2"]
    assert asked.count(("q", "b2")) == 2


def test_match_answers_from_the_list_loaded_at_start_best_first(ask: Ask) -> None:
    status, answer = ask(
        "POST", "/match", {"id": "q", "name": "Marrowick oven built in"}
    )

    assert status == 200
    assert [(link["left"], link["right"]) for link in answer["links"]] == [("q", "b2")]
    assert answer["links"][0]["decision"] == "match"


def test_match_answers_with_no_links_when_nothing_is_likely(ask: Ask) -> None:
    row = {"id": "q", "name": "Marrowick garden rake with long handle"}

    assert ask("POST", "/match", row) == (200, {"links": []})
    assert ask("POST", "/match", {"id": "q", "name": "!"}) == (200, {"links": []})


def test_screen_answers_with_the_listed_parties_it_may_be_and_why(ask: Ask) -> None:
    status, answer = ask(
        "POST",
        "/screen",
        {
            "name": "Orvel Tanzimov",
            "aliases": ["Orvel Bertovich Tanzimov"],
            "birth": "1963-08-20",
            "countries": ["RU"],
            "identifiers": [],
            "kind": "person",
        },
    )

    assert status == 200
    [hit] = answer["hits"]
    assert (hit["source"], hit["id"], hit["kind"]) == ("TEST", "t1", "person")
    assert hit["listed_as"] == "Orvel Bertovich Tanzimov"
    assert hit["decision"] == "match"
    assert 0 < hit["score"] <= 1
    assert any("date of birth agrees" in line for line in hit["evidence"])


def test_screen_finds_nobody_for_an_unlisted_name(ask: Ask) -> None:
    status, answer = ask("POST", "/screen", {"name": "Wexley Plumbottom"})

    assert (status, answer) == (200, {"hits": [], "not_compared": []})


def test_screen_says_which_part_of_the_party_it_could_not_compare(ask: Ask) -> None:
    status, answer = ask(
        "POST", "/screen", {"name": "Βέξλι", "countries": ["Zorvania"]}
    )

    assert (status, answer["hits"]) == (200, [])
    assert [line.split()[0] for line in answer["not_compared"]] == ["Greek", "country"]


def test_a_list_without_the_column_the_model_reads_is_refused_at_the_start() -> None:
    misnamed = [Row("b1", {"name": "Quillon case"}), Row("b2", {"name": "Oven"})]

    with pytest.raises(ValueError, match="list to match against has no column 'title'"):
        Service(engine(), misnamed)


def test_a_column_only_some_rows_have_is_not_missing(ask: Ask) -> None:
    left = [{"id": "1", "name": None}, {"id": "2", "name": "Marrowick built in oven"}]
    right = [{"id": "x"}, {"id": "y", "title": "Marrowick built in oven"}]

    status, answer = ask("POST", "/link", {"left": left, "right": right})

    assert status == 200
    assert [(link["left"], link["right"]) for link in answer["links"]] == [("2", "y")]
    assert ask("POST", "/match", {"id": "q", "name": None}) == (200, {"links": []})
    assert ask("POST", "/link", {"left": [], "right": right}) == (200, {"links": []})


def test_an_empty_list_is_refused_because_it_would_match_nothing_silently() -> None:
    with pytest.raises(ValueError, match="holds no rows"):
        Service(engine(), [])


# --- what it refuses ----------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "body", "why"),
    [
        ("/link", b"{", "not valid JSON"),
        ("/link", b"[" * 200_000, "not valid JSON"),
        ("/link", [], "expected an object"),
        ("/link", {"left": []}, "'right' is missing"),
        ("/link", {"left": {}, "right": []}, "'left' must be a list"),
        ("/link", {"left": [], "right": [], "limits": 3}, "unknown field 'limits'"),
        (
            "/link",
            {"left": [{"name": "a"}], "right": []},
            "left, row 1: the row has no",
        ),
        (
            "/link",
            {"left": [], "right": [{"id": 1}, {"id": "1"}]},
            "right, row 2: the identifier is used twice",
        ),
        ("/match", {"name": "a"}, "the row has no 'id'"),
        ("/match", "a", "the row is not an object"),
        ("/match", {"id": "1", "title": "a"}, "the row has no column 'name'"),
        (
            "/link",
            {"left": [{"id": 1, "title": "a"}], "right": [{"id": 1, "title": "a"}]},
            "the left list has no column 'name'",
        ),
        (
            "/link",
            {"left": [{"id": 1, "name": "a"}], "right": [{"id": 1, "name": "a"}]},
            "the right list has no column 'title'",
        ),
        ("/screen", {"birth": "1963"}, "'name' is missing"),
        ("/screen", {"name": " "}, "'name' is empty"),
        ("/screen", {"name": "???"}, "letters"),
        ("/screen", {"name": "a", "dob": "1963"}, "unknown field 'dob'"),
        ("/screen", {"name": ["a"]}, "'name' must be text"),
        ("/screen", {"name": "a", "countries": "RU"}, "'countries' must be a list"),
        (
            "/screen",
            {"name": "a", "aliases": [None]},
            "'aliases' must be a list of text",
        ),
        ("/screen", {"name": "a", "kind": "ship"}, "'kind' must be one of person"),
    ],
)
def test_a_request_that_is_not_well_formed_is_refused_with_the_reason(
    ask: Ask, path: str, body: object, why: str
) -> None:
    status, answer = ask("POST", path, body)

    assert status == 400
    assert why in answer["error"]


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [("GET", "/", 404), ("POST", "/fit", 404), ("PUT", "/link", 501)],
)
def test_what_does_not_exist_is_refused_in_json_too(
    ask: Ask, method: str, path: str, status: int
) -> None:
    found, answer = ask(method, path)

    assert found == status
    assert answer["error"]


def test_a_body_over_the_limit_is_refused_and_the_client_can_read_why(
    ask: Ask, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server_module, "MAX_BODY", 1_000_000)

    status, answer = ask("POST", "/match", b" " * 5_000_000)

    assert status == 413
    assert "1000000 bytes" in answer["error"]


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        (b"", b"411"),
        (b"Content-Length: many\r\n", b"400"),
        (b"Content-Length: -5\r\n", b"400"),
        (b"Content-Length: 50\r\n", b"400"),
        (b"Transfer-Encoding: chunked\r\n", b"411"),
    ],
)
def test_a_body_whose_length_is_not_as_declared_is_refused(
    headers: bytes, status: bytes
) -> None:
    server = Server(("127.0.0.1", 0), Service(listed=LISTED))
    with running(server):
        answer = raw(
            server.server_port,
            b"POST /screen HTTP/1.1\r\nHost: localhost\r\n" + headers + b"\r\n{}",
        )

    assert answer.startswith(b"HTTP/1.1 " + status)


def test_work_beyond_the_limit_is_told_to_come_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "WORKERS", 1)
    monkeypatch.setattr(server_module, "PATIENCE", 0.05)
    service = Service(listed=LISTED)
    entered, release = threading.Event(), threading.Event()

    def slow(document: object) -> object:
        entered.set()
        release.wait(20)
        return {"done": document}

    service.endpoints["/slow"] = slow
    with running(Server(("127.0.0.1", 0), service)) as ask:
        first: list[tuple[int, Any]] = []
        worker = threading.Thread(
            target=lambda: first.append(ask("POST", "/slow", "a"))
        )
        worker.start()
        assert entered.wait(20)

        assert ask("POST", "/screen", {"name": "a"})[0] == 503
        assert ask("GET", "/health")[0] == 200
        release.set()
        worker.join()

        assert first == [(200, {"done": "a"})]
        assert ask("POST", "/screen", {"name": "a"})[0] == 200


def connected(server: Server) -> socket.socket:
    return socket.create_connection(("127.0.0.1", server.server_port), timeout=20)


def test_idle_connections_shut_nobody_out() -> None:
    server = Server(("127.0.0.1", 0), Service(listed=LISTED), token="sesame")
    with running(server) as ask:
        idle = [connected(server) for _ in range(server_module.CONNECTIONS + 5)]

        assert ask("GET", "/health")[0] == 200
        right = {"Authorization": "Bearer sesame"}
        assert ask("POST", "/screen", {"name": "a"}, **right)[0] == 200
        assert idle[0].recv(1) == b""  # the oldest made room
        for connection in idle:
            connection.close()


def half_sent(server: Server, token: str) -> socket.socket:
    connection = connected(server)
    connection.sendall(
        b"POST /screen HTTP/1.1\r\nHost: localhost\r\nContent-Length: 14\r\n"
        + f"Authorization: Bearer {token}\r\n\r\n".encode()
        + b'{"name":'
    )
    return connection


def test_only_requests_that_may_be_answered_count_towards_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "CONNECTIONS", 2)
    server = Server(("127.0.0.1", 0), Service(listed=LISTED), token="sesame")
    right = {"Authorization": "Bearer sesame"}
    with running(server) as ask:
        wrong = [half_sent(server, "wrong") for _ in range(4)]
        assert ask("POST", "/screen", {"name": "a"}, **right)[0] == 200

        kept = [half_sent(server, "sesame") for _ in range(2)]
        while len(server.admitted) < 2:
            time.sleep(0.01)
        status, answer = ask("POST", "/screen", {"name": "a"}, **right)
        assert (status, answer["error"]) == (503, "busy: try again later")
        assert ask("GET", "/health")[0] == 200

        for connection in kept:  # a newcomer never displaces them
            connection.sendall(b' "ab"}')
            assert connection.recv(15) == b"HTTP/1.1 200 OK"
        for connection in (*wrong, *kept):
            connection.close()


def trickled(connection: socket.socket) -> bytes:
    """Send a byte at a time, each well within any pause, until the server has enough."""
    connection.settimeout(0.02)
    for _ in range(500):
        try:
            return connection.recv(65536)
        except TimeoutError:
            connection.sendall(b" ")
    raise AssertionError("the server never lost patience")


def test_a_request_that_trickles_in_is_cut_off_at_a_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "DEADLINE", 0.3)
    server = Server(("127.0.0.1", 0), Service(listed=LISTED))
    request = b"POST /screen HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9999\r\n"
    with running(server):
        with connected(server) as connection:
            connection.sendall(request + b"\r\n{")
            assert trickled(connection).startswith(b"HTTP/1.1 408")
        with connected(server) as connection:
            connection.sendall(request + b"X-Slow:")
            assert trickled(connection) == b""


def test_a_client_that_never_pauses_is_cut_off_at_the_deadline_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "DEADLINE", 0.0)
    server = Server(("127.0.0.1", 0), Service(listed=LISTED))
    with running(server):
        assert raw(server.server_port, b"") == b""


def test_an_answer_may_take_longer_than_the_deadline_for_asking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "DEADLINE", 0.2)
    service = Service(listed=LISTED)

    def slow(document: object) -> object:
        time.sleep(0.4)
        return document

    service.endpoints["/slow"] = slow
    with running(Server(("127.0.0.1", 0), service)) as ask:
        assert ask("POST", "/slow", "a") == (200, "a")


# --- who may ask --------------------------------------------------------------


@pytest.mark.parametrize("host", ["0.0.0.0", "", "localhost"])
def test_an_address_others_may_reach_needs_a_token(host: str) -> None:
    with pytest.raises(ValueError, match="needs a token"):
        Server((host, 0), Service(listed=LISTED))


def test_only_the_holder_of_the_token_is_answered() -> None:
    server = Server(("0.0.0.0", 0), Service(listed=LISTED), token="sésame")
    body = {"name": "Wexley Plumbottom"}
    with running(server) as ask:
        for header in ("", "Bearer", "Bearer sesame", "Basic sésame"):
            sent = header.encode().decode("latin-1")
            assert ask("POST", "/screen", body, Authorization=sent)[0] == 401
        assert ask("POST", "/screen", body)[0] == 401
        assert ask("GET", "/health")[0] == 200

        right = "Bearer sésame".encode().decode("latin-1")
        assert ask("POST", "/screen", body, Authorization=right)[0] == 200
        elsewhere = ask(
            "POST", "/screen", body, Authorization=right, Host="match.example"
        )
        assert elsewhere[0] == 200


def test_without_a_token_a_web_page_cannot_reach_the_server_through_the_browser(
    ask: Ask,
) -> None:
    """A page can point its own domain at 127.0.0.1, but the browser still names it."""
    status, answer = ask("POST", "/screen", {"name": "a"}, Host="evil.example:80")

    assert status == 403
    assert "token" in answer["error"]
    assert ask("POST", "/screen", {"name": "a"}, Host="localhost:80")[0] == 200


# --- what it writes down ------------------------------------------------------


def test_the_log_names_the_endpoint_and_never_the_contents(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    service = Service(engine(), STOCK, LISTED)

    def broken(document: object) -> object:
        raise ValueError(f"cannot use {document}")

    service.endpoints["/broken"] = broken
    server = Server(("127.0.0.1", 0), service)
    with running(server) as ask:
        assert ask("POST", "/match", {"id": SECRET, "name": SECRET})[0] == 200
        assert ask("POST", "/match", {SECRET: [SECRET]})[0] == 400
        assert ask("GET", f"/match?name={SECRET}")[0] == 404
        status, answer = ask("POST", "/broken", SECRET)
        assert (status, answer) == (500, {"error": "internal error"})
        raw(server.server_port, f"{SECRET}\r\n\r\n".encode())
        raw(server.server_port, f"{SECRET} / HTTP/1.1\r\n\r\n".encode())

    log = capfd.readouterr().err
    assert "POST /match 200" in log
    assert "POST /match 400" in log
    assert "GET - 404" in log
    assert "POST /broken 500" in log
    assert "ValueError at test_server.py:" in log
    assert SECRET not in log


def test_a_client_that_hangs_up_leaves_one_line_and_no_traceback(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    service = Service(listed=LISTED)

    def disconnected(document: object) -> object:
        return document

    service.endpoints["/echo"] = disconnected

    def broken_pipe(*_: object) -> None:
        raise BrokenPipeError(SECRET)

    monkeypatch.setattr(server_module.Handler, "send_response", broken_pipe)
    server = Server(("127.0.0.1", 0), service)
    with running(server):
        raw(
            server.server_port,
            b"POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        )

    log = capfd.readouterr().err
    assert "BrokenPipeError" in log
    assert "Traceback" not in log
    assert SECRET not in log
