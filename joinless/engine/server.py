# SPDX-License-Identifier: MIT
"""The matching engine over HTTP, on a machine its user runs (ADR-0018, RFC-0006).

It speaks plain HTTP. Anything that crosses a network belongs behind a proxy that adds TLS,
because the token and the records are readable on the wire otherwise.

The log holds a time, the client's address, an endpoint and a status, and never anything a
request carried: a URL, a header or an error message can each hold a record.
"""

from __future__ import annotations

import hmac
import io
import json
import socket
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from threading import BoundedSemaphore, Lock
from typing import Any

from joinless.engine.compare import Role, Schema
from joinless.engine.files import BadRow, cells_of, parse_json, row_of
from joinless.engine.index import Index
from joinless.engine.pipeline import Engine
from joinless.engine.sanctions import (
    Hit,
    Kind,
    ListedParty,
    Party,
    Screener,
    Unscreenable,
    unread,
)
from joinless.engine.second import Reader
from joinless.engine.types import Link, Row

LOCAL = "127.0.0.1"

MAX_BODY = 16 * 1024 * 1024
CONNECTIONS = 32  # requests admitted at once, and connections yet to show they may be
DEADLINE = 60.0  # seconds a client has to send its whole request
WORKERS = 4  # requests computed at once; more would only take turns on Python's lock
PATIENCE = 10.0  # seconds a request waits for a worker before it is told to come back
BUSY = "busy: try again later"

_CANDIDATES = 20  # as many as ``Engine.link`` compares
_BACKGROUND = 1000  # listed rows that show how common a word is; read on every request

Endpoint = Callable[[Any], Any]


class Service:
    """The endpoints, each present only if it was given what it needs."""

    def __init__(
        self,
        engine: Engine | None = None,
        rows: Iterable[Row] | None = None,
        listed: Sequence[ListedParty] = (),
        reader: Reader | None = None,
    ) -> None:
        self.endpoints: dict[str, Endpoint] = {}
        if engine:
            self.endpoints["/link"] = _linking(engine, reader)
        if rows is not None:
            if engine is None:
                raise ValueError("a list to match against needs a model")
            self.endpoints["/match"] = _matching(engine, list(rows), reader)
        if listed:
            self.endpoints["/screen"] = _screening(Screener(listed))
        if not self.endpoints:
            raise ValueError("nothing to serve: give a model or a sanctions list")


def _linking(engine: Engine, reader: Reader | None) -> Endpoint:
    sides = ("left",) if engine.schema.one_list else ("left", "right")

    def link(document: Any) -> Any:
        _check_fields(document, required=sides)
        lists = [_rows(document[side], side) for side in sides]
        for side, rows in zip(sides, lists, strict=True):
            if rows:
                found = {name for row in rows for name in row.fields}
                _check_titles(engine.schema, side, found, f"the {side} list")
        links = engine.link(*lists, reader=reader)
        return {"links": [asdict(found) for found in links]}

    return link


def _matching(engine: Engine, stock: list[Row], reader: Reader | None) -> Endpoint:
    if not stock:
        raise ValueError("the list to match against holds no rows")
    found = {name for row in stock for name in row.fields}
    _check_titles(engine.schema, "right", found, "the list to match against")
    index = Index.build(stock)
    by_id = {row.id: row for row in stock}
    unsure_from = engine.policy_for(reader).unsure_from
    background = stock[:: len(stock) // _BACKGROUND + 1]

    def match(document: Any) -> Any:
        row = row_of(cells_of(document))
        _check_titles(engine.schema, "left", document, "the row")
        near = [by_id[found.id] for found in index.candidates(row, _CANDIDATES)]
        if engine.schema.one_list:  # where the same identifier is the same record
            near = [other for other in near if other.id != row.id]
        pairs = [(row, other) for other in near]
        links = engine.score_pairs(pairs, background, reader=reader)
        likely = [x for x in links if x.probability >= unsure_from]
        likely.sort(key=_probability, reverse=True)
        return {"links": [asdict(found) for found in likely]}

    return match


def _check_titles(schema: Schema, side: str, found: Iterable[str], what: str) -> None:
    """Refuse what lacks a title column: it would match nothing, and nobody would know."""
    titles = {getattr(f, side) for f in schema.paired if f.role is Role.TITLE}
    if missing := titles.difference(found):
        raise BadRow(
            f"{what} has no column {min(missing)!r}, which the model reads names from"
        )


def _probability(link: Link) -> float:
    return link.probability


def _screening(screener: Screener) -> Endpoint:
    def screen(document: Any) -> Any:
        party = _party(document)
        try:
            hits = screener.screen(party)
        except Unscreenable as error:
            raise BadRow(str(error)) from error
        return {
            "hits": [hit_as_json(hit) for hit in hits],
            "not_compared": unread(party),
        }

    return screen


def hit_as_json(hit: Hit) -> dict[str, Any]:
    return {
        "source": hit.listed.source,
        "id": hit.listed.id,
        "kind": hit.listed.kind,
        "listed_as": hit.listed.names[0].text,
        "matched_name": hit.name,
        "score": hit.score,
        "decision": hit.decision,
        "evidence": list(hit.evidence),
    }


def _check_fields(
    document: Any, required: Sequence[str], optional: Sequence[str] = ()
) -> None:
    """A misspelt field is refused: ignoring it would answer a question nobody asked."""
    if not isinstance(document, dict):
        raise BadRow("expected an object")
    for name in required:
        if name not in document:
            raise BadRow(f"{name!r} is missing")
    for name in document:
        if name not in (*required, *optional):
            raise BadRow(f"unknown field {name!r}")


def _rows(document: Any, side: str) -> list[Row]:
    if not isinstance(document, list):
        raise BadRow(f"{side!r} must be a list")
    rows: dict[str, Row] = {}
    for number, item in enumerate(document, start=1):
        try:
            row = row_of(cells_of(item))
            if row.id in rows:
                raise BadRow("the identifier is used twice")
        except BadRow as error:
            raise BadRow(f"{side}, row {number}: {error}") from error
        rows[row.id] = row
    return list(rows.values())


def _party(document: Any) -> Party:
    several = ("aliases", "countries", "identifiers")
    _check_fields(document, ("name",), ("birth", "kind", *several))
    for name in ("name", "birth", "kind"):
        if not isinstance(document.get(name, ""), str):
            raise BadRow(f"{name!r} must be text")
    for name in several:
        values = document.get(name, [])
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise BadRow(f"{name!r} must be a list of text")
    if not document["name"].strip():
        raise BadRow("'name' is empty")
    if document.get("kind", Kind.UNKNOWN) not in list(Kind):
        raise BadRow(f"'kind' must be one of {', '.join(Kind)}")
    return Party(
        name=document["name"],
        birth=document.get("birth", ""),
        kind=Kind(document.get("kind", Kind.UNKNOWN)),
        **{name: tuple(document.get(name, ())) for name in several},
    )


class Refused(Exception):
    """An answer other than 200, with a reason that is safe to send."""

    def __init__(self, status: HTTPStatus, reason: str) -> None:
        super().__init__(reason)
        self.status = status


class Server(ThreadingHTTPServer):
    """Bounded in connections, in work and in what one request may send.

    A connection waits until its request shows that it may be answered. When too many wait,
    the oldest is dropped, so connections that say nothing never keep anybody out. A request
    that was admitted keeps its place, and past the limit the next is told to come back.
    """

    request_queue_size = 64

    def __init__(
        self, address: tuple[str, int], service: Service, token: str = ""
    ) -> None:
        if address[0] != LOCAL and not token:
            raise ValueError(f"listening on anything but {LOCAL} needs a token")
        self.endpoints = service.endpoints
        self.token = token
        self.admitted: set[socket.socket] = set()
        self._waiting: dict[socket.socket, None] = {}  # oldest first
        self._places = Lock()
        self._workers = BoundedSemaphore(WORKERS)
        super().__init__(address, Handler)

    def server_bind(self) -> None:
        """As the base class, less its DNS lookup of this machine's own name."""
        TCPServer.server_bind(self)
        host, self.server_port = self.server_address[:2]
        self.server_name = str(host)

    def process_request(self, request: Any, client_address: Any) -> None:
        with self._places:
            self._waiting[request] = None
            if len(self._waiting) > CONNECTIONS:
                oldest = next(iter(self._waiting))
                del self._waiting[oldest]
                with suppress(OSError):  # its client may have gone already
                    oldest.shutdown(socket.SHUT_RDWR)
        super().process_request(request, client_address)

    def admit(self, request: socket.socket) -> None:
        with self._places:
            if len(self.admitted) >= CONNECTIONS:
                raise Refused(HTTPStatus.SERVICE_UNAVAILABLE, BUSY)
            self._waiting.pop(request, None)
            self.admitted.add(request)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._places:
                self._waiting.pop(request, None)
                self.admitted.discard(request)

    def handle_error(self, request: Any, client_address: Any) -> None:
        """The base class prints the message, which may quote a record."""
        print(_where(sys.exception()), file=sys.stderr, flush=True)

    def compute(self, endpoint: Endpoint, body: bytes) -> Any:
        if not self._workers.acquire(timeout=PATIENCE):
            raise Refused(HTTPStatus.SERVICE_UNAVAILABLE, BUSY)
        try:
            return endpoint(parse_json(body))
        except BadRow as error:
            raise Refused(HTTPStatus.BAD_REQUEST, str(error)) from error
        except Exception as error:
            print(_where(error), file=sys.stderr, flush=True)
            raise Refused(HTTPStatus.INTERNAL_SERVER_ERROR, "internal error") from error
        finally:
            self._workers.release()


def _where(error: BaseException | None) -> str:
    """What went wrong and where, without the message."""
    frames = traceback.extract_tb(error.__traceback__ if error else None)
    places = [f"{Path(frame.filename).name}:{frame.lineno}" for frame in frames[-1:]]
    return " at ".join([type(error).__name__, *places])


class _Incoming(io.RawIOBase):
    """What a client sends, until one deadline for all of it.

    A socket's own timeout starts again at every byte.
    """

    def __init__(self, connection: socket.socket) -> None:
        self._connection = connection
        self._until = time.monotonic() + DEADLINE

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        left = self._until - time.monotonic()
        if left <= 0:
            raise TimeoutError
        self._connection.settimeout(left)
        return self._connection.recv_into(buffer)


class Handler(BaseHTTPRequestHandler):
    """One request per connection."""

    server: Server
    protocol_version = "HTTP/1.1"
    timeout = 30  # seconds a client has to take the answer

    def setup(self) -> None:
        super().setup()
        self.rfile.close()
        self.rfile = io.BufferedReader(_Incoming(self.connection))

    def do_GET(self) -> None:
        if self.path == "/health":
            endpoints = sorted(self.server.endpoints)
            self._answer(HTTPStatus.OK, {"status": "ok", "endpoints": endpoints})
        else:
            self._answer(HTTPStatus.NOT_FOUND, {"error": "GET answers /health only"})

    def do_POST(self) -> None:
        try:
            size = self._size()
            try:
                endpoint = self._endpoint()
                if size > MAX_BODY:
                    raise Refused(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        f"the body may hold at most {MAX_BODY} bytes",
                    )
                self.server.admit(self.connection)
            except Refused:
                self._discard(size)
                raise
            try:
                body = self.rfile.read(size)
            except TimeoutError as error:
                raise Refused(
                    HTTPStatus.REQUEST_TIMEOUT,
                    f"the request took longer than {DEADLINE:.0f} seconds to arrive",
                ) from error
            if len(body) < size:
                raise Refused(HTTPStatus.BAD_REQUEST, "the body ended early")
            answer = self.server.compute(endpoint, body)
        except Refused as refusal:
            self._answer(refusal.status, {"error": str(refusal)})
        else:
            self._answer(HTTPStatus.OK, answer)

    def _size(self) -> int:
        size = self.headers.get("Content-Length")
        if size is None:
            raise Refused(HTTPStatus.LENGTH_REQUIRED, "send a Content-Length")
        if not size.isdecimal() or len(size) > 15:
            raise Refused(HTTPStatus.BAD_REQUEST, "the Content-Length is not a length")
        return int(size)

    def _endpoint(self) -> Endpoint:
        token = self.server.token
        if token:
            given = self.headers.get("Authorization", "").encode("latin-1", "replace")
            if not hmac.compare_digest(given, f"Bearer {token}".encode()):
                raise Refused(HTTPStatus.UNAUTHORIZED, "send the right bearer token")
        elif self.headers.get("Host", "").split(":")[0] not in (LOCAL, "localhost"):
            # A web page can point its own domain here, but not hide that domain's name.
            raise Refused(
                HTTPStatus.FORBIDDEN, f"only {LOCAL} is answered without a token"
            )
        if self.path not in self.server.endpoints:
            known = ", ".join(sorted(self.server.endpoints))
            raise Refused(HTTPStatus.NOT_FOUND, f"this server answers only {known}")
        return self.server.endpoints[self.path]

    def _discard(self, size: int) -> None:
        """Read what is being sent, within reason: a client still sending misses the answer."""
        left = min(size, 10 * MAX_BODY)
        while left and (chunk := self.rfile.read(min(left, 65536))):
            left -= len(chunk)

    def _answer(self, status: int, document: object) -> None:
        self._log(status)
        self.connection.settimeout(self.timeout)
        body = json.dumps(document).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def send_error(
        self, code: int, message: str | None = None, explain: str | None = None
    ) -> None:
        """The base class answers in HTML and quotes the request."""
        self._answer(code, {"error": HTTPStatus(code).phrase})

    def _log(self, status: int) -> None:
        known = ("/health", *self.server.endpoints)
        path = getattr(self, "path", "")
        method = self.command if self.command in ("GET", "POST") else "-"
        super().log_message("%s %s %d", method, path if path in known else "-", status)

    def log_message(self, format: str, *args: Any) -> None:
        """Silences the base class, which logs whole request lines."""
