# SPDX-License-Identifier: MIT
"""The self-hosted HTTP server: ``joinless serve``.

Standard library only (:class:`http.server.ThreadingHTTPServer`). JSON in, JSON out.

======  ==============  ======================================================
Method  Path            Does
======  ==============  ======================================================
GET     ``/healthz``    ``{"status": "ok"}``
GET     ``/v1/model``   package version; the model's schema, thresholds and
                        SHA-256; the watchlist's size, sources and thresholds
POST    ``/v1/score``   ``{left, right, pairs}`` → ``{results}``, one per pair
POST    ``/v1/link``    ``{left, right, one_to_one?}`` → ``{results}``
POST    ``/v1/screen``  ``{name, birth_date?, country?, kind?, limit?,
                        include_non_matches?}`` → ``{decision, hits}``
======  ==============  ======================================================

Records are JSON objects with an ``id``; pairs are ``[left_id, right_id]`` or
``{"left_id", "right_id"}``. Each result is ``{left_id, right_id, probability,
decision, reason}``; ``one_to_one`` defaults to false, as on the command line.

Errors are ``{"error": {"status", "message"}}`` with a 4xx status: 400 for a body
that is not JSON or has the wrong shape, 404 for an unknown path, 405 for the wrong
method, 411 when ``Content-Length`` is missing, 413 when the body is over the limit
(checked before it is read), 415 when the body is declared as something other than
JSON, 422 when the engine refuses the content (an unknown id, a record without one),
and 503 when the endpoint's model or watchlist was not loaded.

The server makes no outbound network call and sends no telemetry. It binds to
``127.0.0.1`` unless told otherwise, and has **no authentication**: put it behind
something that has one before exposing it beyond the machine. It loads the model
with :mod:`pickle`, so serve only model files you made or trust.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import ipaddress
import json
import math
import sys
import threading
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from joinless.engine.io import InputError, scored_to_dict
from joinless.engine.matcher import Matcher
from joinless.engine.sanctions.screen import Screener
from joinless.engine.sanctions.watchlist import WatchlistError, load_watchlist
from joinless.engine.thresholds import Decision

_GET = {"/healthz", "/v1/model"}
_POST = {"/v1/score", "/v1/link", "/v1/screen"}
_REQUEST_TIMEOUT = 60


class _HTTPError(Exception):
    def __init__(
        self, status: int, message: str, headers: dict[str, str] | None = None
    ):
        super().__init__(message)
        self.status = status
        self.message = message
        self.headers = headers or {}


def _records(body: dict[str, Any], side: str) -> list[dict[str, Any]]:
    value = body.get(side)
    if not isinstance(value, list) or not all(isinstance(r, dict) for r in value):
        raise _HTTPError(400, f"{side!r} must be a list of record objects")
    return value


def _pairs(body: dict[str, Any]) -> list[tuple[Any, Any]]:
    value = body.get("pairs")
    if not isinstance(value, list):
        raise _HTTPError(400, "'pairs' must be a list of [left_id, right_id]")
    out = []
    for pair in value:
        if isinstance(pair, list) and len(pair) == 2:
            out.append((pair[0], pair[1]))
        elif isinstance(pair, dict) and {"left_id", "right_id"} <= set(pair):
            out.append((pair["left_id"], pair["right_id"]))
        else:
            raise _HTTPError(
                400, f"each pair must be [left_id, right_id], not {pair!r}"
            )
    return out


def _optional(body: dict[str, Any], key: str, kind: type, default: Any) -> Any:
    value = body.get(key, default)
    if value is not default and (
        not isinstance(value, kind) or (kind is int and isinstance(value, bool))
    ):
        raise _HTTPError(400, f"{key!r} must be a {kind.__name__}")
    return value


class Service:
    """What the endpoints answer, independent of HTTP."""

    def __init__(
        self,
        matcher: Matcher | None,
        model_sha256: str | None,
        screener: Screener | None,
    ) -> None:
        self.matcher = matcher
        self.model_sha256 = model_sha256
        self.screener = screener
        self._lock = threading.Lock()

    @classmethod
    def load(cls, *, model: Path | None, watchlists: Sequence[Path]) -> Service:
        matcher = digest = None
        if model is not None:
            try:
                data = Path(model).read_bytes()
            except OSError as exc:
                raise InputError(f"{model}: cannot be read ({exc.strerror})") from None
            digest = hashlib.sha256(data).hexdigest()
            matcher = Matcher.load(model)
        screener = None
        if watchlists:
            screener = Screener(
                [e for path in watchlists for e in load_watchlist(path)]
            )
        return cls(matcher, digest, screener)

    @staticmethod
    def _jsonable(value: float) -> float | None:
        return None if math.isinf(value) else value

    def model_info(self) -> dict[str, Any]:
        matcher = None
        if self.matcher is not None:
            t = self.matcher.thresholds
            matcher = {
                "sha256": self.model_sha256,
                "schema": [
                    {"name": f.name, "kind": f.kind, "left": f.left, "right": f.right}
                    for f in self.matcher.schema.fields
                ],
                "thresholds": {
                    "low": self._jsonable(t.low),
                    "high": self._jsonable(t.high),
                    "forced": self._jsonable(t.forced),
                    "target_precision": t.target_precision,
                },
            }
        return {
            "version": importlib.metadata.version("joinless"),
            "matcher": matcher,
            "watchlist": None if self.screener is None else self.screener.describe(),
        }

    def _need_matcher(self) -> Matcher:
        if self.matcher is None:
            raise _HTTPError(503, "no model loaded: start the server with --model")
        return self.matcher

    def answer(self, path: str, body: Any) -> dict[str, Any]:
        if path == "/healthz":
            return {"status": "ok"}
        if path == "/v1/model":
            return self.model_info()
        if not isinstance(body, dict):
            raise _HTTPError(400, "the request body must be a JSON object")
        try:
            if path == "/v1/screen":
                return self._screen(body)
            matcher = self._need_matcher()
            left, right = _records(body, "left"), _records(body, "right")
            if path == "/v1/score":
                pairs = _pairs(body)
                with self._lock:
                    scored = matcher.score_pairs(left, right, pairs)
            else:
                one_to_one = _optional(body, "one_to_one", bool, False)
                with self._lock:
                    scored = matcher.link(left, right, one_to_one=one_to_one)
        except ValueError as exc:
            raise _HTTPError(422, str(exc)) from None
        return {"results": [scored_to_dict(s) for s in scored]}

    def _screen(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.screener is None:
            raise _HTTPError(
                503, "no watchlist loaded: start the server with --watchlist"
            )
        name = body.get("name")
        if not isinstance(name, str):
            raise _HTTPError(400, "'name' must be a string")
        limit = _optional(body, "limit", int, 10)
        if limit < 1:
            raise _HTTPError(400, "'limit' must be at least 1")
        hits = self.screener.screen(
            name,
            birth_date=_optional(body, "birth_date", str, None),
            country=_optional(body, "country", str, None),
            kind=_optional(body, "kind", str, None),
            limit=limit,
            include_non_matches=_optional(body, "include_non_matches", bool, False),
        )
        decisions = {h.decision for h in hits}
        overall = next(
            (d for d in (Decision.MATCH, Decision.UNSURE) if d in decisions),
            Decision.NON_MATCH,
        )
        return {"decision": str(overall), "hits": [h.to_dict() for h in hits]}


def make_server(
    service: Service, host: str, port: int, *, max_body_bytes: int
) -> ThreadingHTTPServer:
    """A server for ``service``; call ``serve_forever`` on it."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "joinless"
        sys_version = ""
        timeout = _REQUEST_TIMEOUT

        def log_message(self, format: str, *args: Any) -> None:
            # Method, path and status only: never a body, which may hold names.
            pass

        def _send(self, status: int, body: object, headers: dict[str, str]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _handle(self, method: str) -> None:
            path = self.path.split("?", 1)[0]
            try:
                if path not in _GET | _POST:
                    raise _HTTPError(404, f"no endpoint at {path}")
                allowed = "GET" if path in _GET else "POST"
                if method != allowed:
                    raise _HTTPError(405, f"{path} takes {allowed}", {"Allow": allowed})
                body = self._body() if method == "POST" else None
                self._send(200, service.answer(path, body), {})
            except _HTTPError as exc:
                if method == "POST":
                    self.close_connection = True
                self._send(
                    exc.status,
                    {"error": {"status": exc.status, "message": exc.message}},
                    exc.headers,
                )

        def _body(self) -> Any:
            declared = self.headers.get("Content-Type", "application/json")
            if declared.split(";", 1)[0].strip().casefold() != "application/json":
                raise _HTTPError(415, "send the body as application/json")
            length_text = self.headers.get("Content-Length")
            if length_text is None:
                raise _HTTPError(411, "a Content-Length header is required")
            try:
                length = int(length_text)
                if length < 0:
                    raise ValueError
            except ValueError:
                raise _HTTPError(400, "Content-Length must be a whole number") from None
            if length > max_body_bytes:
                raise _HTTPError(
                    413, f"the body is over the limit of {max_body_bytes} bytes"
                )
            try:
                return json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise _HTTPError(400, "the body is not valid JSON") from None

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    return ThreadingHTTPServer((host, port), Handler)


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def main(
    args: argparse.Namespace,
    *,
    on_ready: Callable[[ThreadingHTTPServer], None] = lambda server: None,
) -> int:
    """``joinless serve``: load, bind, serve until interrupted."""
    if args.model is None and not args.watchlist:
        print("joinless: serve needs --model, --watchlist, or both", file=sys.stderr)
        return 1
    try:
        service = Service.load(model=args.model, watchlists=args.watchlist)
    except (InputError, WatchlistError, ValueError) as exc:
        print(f"joinless: {exc}", file=sys.stderr)
        return 1
    server = make_server(
        service, args.host, args.port, max_body_bytes=args.max_body_bytes
    )
    host, port = str(server.server_address[0]), int(server.server_address[1])
    loaded = []
    if service.matcher is not None:
        loaded.append(f"model {args.model}")
    if service.screener is not None:
        loaded.append(f"{service.screener.describe()['entries']} watchlist entries")
    print(
        f"joinless: listening on http://{host}:{port} ({', '.join(loaded)})",
        file=sys.stderr,
    )
    if not _is_loopback(args.host):
        print(
            "joinless: warning: bound beyond this machine, and there is no "
            "authentication",
            file=sys.stderr,
        )
    try:
        on_ready(server)
        server.serve_forever()
    except KeyboardInterrupt:
        print("joinless: stopped", file=sys.stderr)
    finally:
        server.server_close()
    return 0
