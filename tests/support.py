from __future__ import annotations

import http.client
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from spark_serve.memory import GIB, MemorySnapshot

CHAT = "/v1/chat/completions"
FIRST = b': first\r\ndata: {"choices":[]}\r\n\r\n'
LAST = b'data: {"usage":{"prompt_tokens":13,\ndata: "completion_tokens":7}}\n\ndata: [DONE]\n\n'
HEALTHY = MemorySnapshot(128 * GIB, 100 * GIB, 8 * GIB, 0)


@dataclass
class Seen:
    path: str
    payload: dict[str, Any]
    authorization: str | None
    caller: str | None


@dataclass
class State:
    seen: list[Seen] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    hold: threading.Event = field(default_factory=threading.Event)
    finish_stream: threading.Event = field(default_factory=threading.Event)
    active: int = 0
    peak: int = 0
    truncate_models: bool = False
    model_status: int = 200
    complete_status: int = 200
    models: list[str] = field(
        default_factory=lambda: ["model", "model-thinking", "model-nothink"]
    )

    def users(self) -> list[str]:
        with self.lock:
            return [
                request.payload["user"] for request in self.seen if "user" in request.payload
            ]


class MockUpstream(ThreadingHTTPServer):
    def __init__(self) -> None:
        self.state = State()
        super().__init__(("127.0.0.1", 0), _Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"


class _Handler(BaseHTTPRequestHandler):
    server: MockUpstream

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _json(self, status: int, data: object) -> None:
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Request-Id", "test-id")
        self.send_header(
            "Content-Length",
            str(len(raw) + int(self.server.state.truncate_models and self.command == "GET")),
        )
        self.end_headers()
        self.wfile.write(raw)

    def _seen(self, payload: dict[str, Any]) -> None:
        self.server.state.seen.append(
            Seen(
                self.path,
                payload,
                self.headers.get("Authorization"),
                self.headers.get("X-Spark-Caller"),
            )
        )

    def do_GET(self) -> None:
        state = self.server.state
        with state.lock:
            self._seen({})
        self._json(state.model_status, {"data": [{"id": name} for name in state.models]})

    def do_POST(self) -> None:
        state = self.server.state
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with state.lock:
            self._seen(payload)
            state.active += 1
            state.peak = max(state.peak, state.active)
        try:
            if payload.get("user", "").startswith("hold"):
                state.hold.wait(6)
            if payload.get("user") == "stall":
                state.hold.wait(6)
                return
            if payload.get("user") == "drop":
                return
            if payload.get("user") == "cut-stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(FIRST) + 256))
                self.end_headers()
                self.wfile.write(FIRST)
                return
            if payload.get("user") == "truncated":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "99")
                self.end_headers()
                self.wfile.write(b"{}")
                return
            if payload.get("user") == "invalid":
                self._json(400, {"error": "bad input"})
            elif state.complete_status != 200:
                self._json(state.complete_status, {"error": "mock error"})
            elif payload.get("stream"):
                self._stream(state)
            elif payload.get("user") == "no-usage":
                self._json(200, {"choices": [{"text": "ok"}]})
            else:
                self._json(
                    200,
                    {
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 2},
                    },
                )
        finally:
            with state.lock:
                state.active -= 1

    def _stream(self, state: State) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for chunk in (FIRST[:6], FIRST[6:], LAST[:11], LAST[11:]):
            self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
            if chunk == FIRST[6:]:
                state.finish_stream.wait(6)
        self.wfile.write(b"0\r\n\r\n")


@contextmanager
def running(server: ThreadingHTTPServer) -> Iterator[None]:
    with server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()


def until(condition: Callable[[], bool], timeout: float = 3) -> None:
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= end:
            raise AssertionError("timed out waiting for test condition")
        time.sleep(0.005)


@dataclass
class Reply:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


def send(
    server: ThreadingHTTPServer,
    caller: str | None = "console",
    user: str = "test",
    *,
    path: str = CHAT,
    data: dict[str, object] | None = None,
    raw: bytes | None = None,
    get: bool = False,
) -> Reply:
    headers = {"Content-Type": "application/json", "Authorization": "test-value"}
    if caller is not None:
        headers["X-Spark-Caller"] = caller
    if raw is None:
        raw = json.dumps({"model": "model", "user": user, **(data or {})}).encode()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=8)
    try:
        conn.request("GET" if get else "POST", path, None if get else raw, headers)
        with conn.getresponse() as response:
            return Reply(response.status, dict(response.getheaders()), response.read())
    finally:
        conn.close()
