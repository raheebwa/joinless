# SPDX-License-Identifier: MIT
"""The self-hosted HTTP server, exercised over a real socket on localhost."""

from __future__ import annotations

import argparse
import http.client
import json
import threading
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from _engine_catalogue import Catalogue, build_catalogue
from _sanctions_fixtures import write_ofac

from joinless.cli import main as cli_main
from joinless.engine import Matcher, Schema
from joinless.engine.server import Service, _is_loopback, make_server
from joinless.engine.server import main as server_main


@pytest.fixture(scope="module")
def catalogue() -> Catalogue:
    return build_catalogue(n_families=20)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory, catalogue: Catalogue) -> Path:
    matcher = Matcher(Schema.infer(catalogue.left, catalogue.right), max_iter=60)
    matcher.fit(catalogue.left, catalogue.right, catalogue.train, catalogue.valid)
    path = tmp_path_factory.mktemp("model") / "model.jl"
    matcher.save(path)
    return path


@pytest.fixture(scope="module")
def watchlist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_ofac(tmp_path_factory.mktemp("lists") / "us-ofac-sdn")


def _serve(service: Service, max_body: int = 1 << 20) -> Iterator[ThreadingHTTPServer]:
    server = make_server(service, "127.0.0.1", 0, max_body_bytes=max_body)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def server(model_path: Path, watchlist: Path) -> Iterator[ThreadingHTTPServer]:
    service = Service.load(model=model_path, watchlists=[watchlist])
    yield from _serve(service, max_body=200_000)


@pytest.fixture(scope="module")
def bare_server() -> Iterator[ThreadingHTTPServer]:
    yield from _serve(Service.load(model=None, watchlists=[]))


def _request(
    server: ThreadingHTTPServer,
    method: str,
    path: str,
    body: object = None,
    *,
    raw: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], http.client.HTTPResponse]:
    host, port = server.server_address[:2]
    connection = http.client.HTTPConnection(str(host), int(port), timeout=30)
    payload = (
        raw
        if raw is not None
        else (None if body is None else json.dumps(body).encode())
    )
    sent = {"Content-Type": "application/json"} if payload is not None else {}
    sent.update(headers or {})
    connection.request(method, path, body=payload, headers=sent)
    response = connection.getresponse()
    data = json.loads(response.read() or b"null")
    connection.close()
    return response.status, data, response


def test_healthz_answers_ok(server: ThreadingHTTPServer) -> None:
    status, body, response = _request(server, "GET", "/healthz")
    assert status == 200
    assert body == {"status": "ok"}
    assert response.getheader("Content-Type") == "application/json"


def test_the_model_endpoint_describes_schema_thresholds_and_version(
    server: ThreadingHTTPServer, model_path: Path
) -> None:
    status, body, _ = _request(server, "GET", "/v1/model")
    assert status == 200
    assert body["version"]
    model = body["matcher"]
    assert {f["name"] for f in model["schema"]} >= {"title"}
    assert set(model["thresholds"]) == {"low", "high", "forced", "target_precision"}
    assert len(model["sha256"]) == 64
    assert body["watchlist"]["entries"] == 5


def test_score_returns_one_result_per_pair_in_order(
    server: ThreadingHTTPServer, catalogue: Catalogue
) -> None:
    pairs = [[lid, rid] for lid, rid, _ in catalogue.test[:6]]
    status, body, _ = _request(
        server,
        "POST",
        "/v1/score",
        {"left": catalogue.left, "right": catalogue.right, "pairs": pairs},
    )
    assert status == 200
    results = body["results"]
    assert [[r["left_id"], r["right_id"]] for r in results] == pairs
    assert all(r["decision"] in {"match", "unsure", "non-match"} for r in results)


def test_score_accepts_pairs_given_as_objects(
    server: ThreadingHTTPServer, catalogue: Catalogue
) -> None:
    status, body, _ = _request(
        server,
        "POST",
        "/v1/score",
        {
            "left": catalogue.left[:3],
            "right": catalogue.right[:3],
            "pairs": [{"left_id": "L0", "right_id": "R0"}],
        },
    )
    assert status == 200
    assert len(body["results"]) == 1


def test_link_one_to_one_keeps_one_link_per_record(
    server: ThreadingHTTPServer, catalogue: Catalogue
) -> None:
    status, body, _ = _request(
        server,
        "POST",
        "/v1/link",
        {"left": catalogue.left, "right": catalogue.right, "one_to_one": True},
    )
    assert status == 200
    kept = [r for r in body["results"] if r["decision"] != "non-match"]
    assert kept
    assert len({r["left_id"] for r in kept}) == len(kept)
    assert len({r["right_id"] for r in kept}) == len(kept)


def test_screen_finds_a_listed_name_with_reasons(server: ThreadingHTTPServer) -> None:
    status, body, _ = _request(
        server,
        "POST",
        "/v1/screen",
        {"name": "Tarek Omar Velloni", "birth_date": "1971-03-14", "kind": "person"},
    )
    assert status == 200
    assert body["decision"] == "match"
    top = body["hits"][0]
    assert top["entry_id"] == "ofac:101"
    assert any("date of birth agrees" in r for r in top["reasons"])


def test_screen_answers_non_match_when_nothing_is_close(
    server: ThreadingHTTPServer,
) -> None:
    status, body, _ = _request(server, "POST", "/v1/screen", {"name": "Zebulon Quayle"})
    assert status == 200
    assert body == {"decision": "non-match", "hits": []}


@pytest.mark.parametrize(
    ("path", "body", "status", "message"),
    [
        ("/v1/score", {"left": [], "right": []}, 400, "pairs"),
        ("/v1/score", {"left": {}, "right": [], "pairs": []}, 400, "left"),
        ("/v1/score", {"left": [1], "right": [], "pairs": []}, 400, "left"),
        ("/v1/score", {"left": [], "right": [], "pairs": [[1]]}, 400, "pair"),
        ("/v1/score", {"left": [], "right": [], "pairs": [7]}, 400, "pair"),
        (
            "/v1/score",
            {"left": [{"id": "a"}], "right": [{"id": "b"}], "pairs": [["a", "zz"]]},
            422,
            "zz",
        ),
        ("/v1/link", {"left": [{"title": "x"}], "right": [{"id": 1}]}, 422, "id"),
        ("/v1/link", {"left": [], "right": [], "one_to_one": "yes"}, 400, "one_to_one"),
        ("/v1/screen", {}, 400, "name"),
        ("/v1/screen", {"name": 5}, 400, "name"),
        ("/v1/screen", {"name": "x", "limit": 0}, 400, "limit"),
        ("/v1/screen", {"name": "x", "include_non_matches": 1}, 400, "include"),
        ("/v1/screen", {"name": "x", "country": 3}, 400, "country"),
        ("/v1/screen", {"name": "x", "kind": "planet"}, 422, "kind"),
        ("/v1/screen", ["not", "an", "object"], 400, "object"),
    ],
)
def test_malformed_requests_get_a_clear_client_error(
    server: ThreadingHTTPServer, path: str, body: object, status: int, message: str
) -> None:
    got, data, _ = _request(server, "POST", path, body)
    assert got == status
    assert message in data["error"]["message"]
    assert data["error"]["status"] == status


def test_a_body_that_is_not_json_is_a_400(server: ThreadingHTTPServer) -> None:
    status, data, _ = _request(server, "POST", "/v1/screen", raw=b"{nope")
    assert status == 400
    assert "JSON" in data["error"]["message"]


def test_a_body_over_the_limit_is_refused_unread(server: ThreadingHTTPServer) -> None:
    status, data, _ = _request(server, "POST", "/v1/screen", raw=b" " * 200_001)
    assert status == 413
    assert "200000" in data["error"]["message"]


def test_a_post_without_a_length_is_refused(server: ThreadingHTTPServer) -> None:
    host, port = server.server_address[:2]
    connection = http.client.HTTPConnection(str(host), int(port), timeout=30)
    connection.putrequest("POST", "/v1/screen")
    connection.putheader("Content-Type", "application/json")
    connection.endheaders()
    response = connection.getresponse()
    assert response.status == 411
    connection.close()


def test_a_bad_content_length_is_a_400(server: ThreadingHTTPServer) -> None:
    status, _, _ = _request(
        server, "POST", "/v1/screen", raw=b"{}", headers={"Content-Length": "-4"}
    )
    assert status == 400


def test_a_body_that_is_not_json_by_its_type_is_a_415(
    server: ThreadingHTTPServer,
) -> None:
    status, _, _ = _request(
        server, "POST", "/v1/screen", raw=b"{}", headers={"Content-Type": "text/plain"}
    )
    assert status == 415


def test_json_with_a_charset_is_accepted(server: ThreadingHTTPServer) -> None:
    status, _, _ = _request(
        server,
        "POST",
        "/v1/screen",
        raw=json.dumps({"name": "Karim Velloni"}).encode(),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    assert status == 200


def test_an_unknown_path_is_a_404_and_a_wrong_method_a_405(
    server: ThreadingHTTPServer,
) -> None:
    assert _request(server, "GET", "/nope")[0] == 404
    status, _, response = _request(server, "GET", "/v1/score")
    assert status == 405
    assert response.getheader("Allow") == "POST"
    status, _, response = _request(server, "POST", "/healthz", {})
    assert status == 405
    assert response.getheader("Allow") == "GET"
    assert _request(server, "POST", "/nope", {})[0] == 404


def test_endpoints_without_their_model_or_list_answer_503(
    bare_server: ThreadingHTTPServer,
) -> None:
    status, data, _ = _request(
        bare_server, "POST", "/v1/score", {"left": [], "right": [], "pairs": []}
    )
    assert status == 503
    assert "--model" in data["error"]["message"]
    status, data, _ = _request(bare_server, "POST", "/v1/screen", {"name": "x"})
    assert status == 503
    assert "--watchlist" in data["error"]["message"]
    status, body, _ = _request(bare_server, "GET", "/v1/model")
    assert status == 200
    assert body["matcher"] is None and body["watchlist"] is None


def test_an_unfitted_threshold_band_is_reported_as_null() -> None:
    service = Service.load(model=None, watchlists=[])
    assert service._jsonable(float("inf")) is None
    assert service._jsonable(0.5) == 0.5


def _serve_args(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "model": None,
        "watchlist": [],
        "host": "127.0.0.1",
        "port": 0,
        "max_body_bytes": 1024,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_serve_starts_on_the_given_address_and_stops_cleanly(
    watchlist: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    started: list[ThreadingHTTPServer] = []

    def ready(server: ThreadingHTTPServer) -> None:
        started.append(server)
        threading.Thread(target=server.shutdown, daemon=True).start()

    code = server_main(_serve_args(watchlist=[watchlist]), on_ready=ready)
    assert code == 0
    assert started[0].server_address[0] == "127.0.0.1"
    err = capsys.readouterr().err
    assert "listening on http://127.0.0.1:" in err
    assert "5 watchlist entries" in err


def test_serve_without_a_model_or_list_refuses_to_start(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert server_main(_serve_args()) == 1
    assert "--model" in capsys.readouterr().err


def test_serve_with_an_unreadable_model_refuses_to_start(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert server_main(_serve_args(model=tmp_path / "absent.jl")) == 1
    assert "absent.jl" in capsys.readouterr().err


def test_serve_with_a_missing_watchlist_refuses_to_start(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert server_main(_serve_args(watchlist=[tmp_path / "none"])) == 1
    assert "does not exist" in capsys.readouterr().err


def test_an_interrupt_stops_the_server_with_success(
    watchlist: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupt(server: ThreadingHTTPServer) -> None:
        raise KeyboardInterrupt

    assert server_main(_serve_args(watchlist=[watchlist]), on_ready=interrupt) == 0
    assert "stopped" in capsys.readouterr().err


def test_the_serve_command_is_wired_into_the_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli_main(["serve", "--port", "0"]) == 1
    assert "--model" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("host", "loopback"),
    [("127.0.0.1", True), ("::1", True), ("localhost", True), ("0.0.0.0", False)],
)
def test_only_loopback_addresses_count_as_local(host: str, loopback: bool) -> None:
    assert _is_loopback(host) is loopback


def test_binding_beyond_the_machine_warns_that_there_is_no_authentication(
    watchlist: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def stop(server: ThreadingHTTPServer) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    args = _serve_args(watchlist=[watchlist], host="0.0.0.0")
    assert server_main(args, on_ready=stop) == 0
    assert "no authentication" in capsys.readouterr().err


def test_serve_with_only_a_model_names_it(
    model_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def stop(server: ThreadingHTTPServer) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    assert server_main(_serve_args(model=model_path), on_ready=stop) == 0
    err = capsys.readouterr().err
    assert f"model {model_path}" in err
    assert "watchlist" not in err
