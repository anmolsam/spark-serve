"""A local, bounded priority proxy for OpenAI-compatible inference."""

from __future__ import annotations

import http.client
import json
import logging
import socket
import sqlite3
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .accounting import Accounting, RequestRecord
from .routing import CALLER, ProxyConfig, route_request
from .scheduler import Priority, PriorityScheduler, QueueFull, QueueTimeout
from .transport import Upstream, read_body
from .usage import EventUsage

_LOG = logging.getLogger(__name__)
_CHAT = "/v1/chat/completions"
_MAX_RESPONSE = 64 * 1024**2


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 128

    def __init__(self, config: ProxyConfig) -> None:
        self.config = config
        self.upstream = Upstream(config.upstream, config.upstream_timeout_s)
        self.scheduler = PriorityScheduler(
            config.max_in_flight, config.max_queue, config.queue_timeout_s, config.aging_s
        )
        self.accounting = Accounting(config.database)
        if ":" in config.host:
            self.address_family = socket.AF_INET6
        super().__init__((config.host, config.port), ProxyHandler)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ProxyHandler(BaseHTTPRequestHandler):
    server: ProxyServer
    timeout = 30
    server_version = "spark-serve"
    sys_version = ""

    def log_message(self, format: str, *args: object) -> None:
        # Never print request lines, client addresses or credentials.
        pass

    def do_GET(self) -> None:
        if self.path.partition("?")[0] != "/v1/models":
            self._error(404, "unknown endpoint")
            return
        self._dispatch(chat=False, post=False)

    def do_POST(self) -> None:
        path = self.path.partition("?")[0]
        if path not in (_CHAT, "/v1/completions"):
            self._error(404, "unknown endpoint")
            return
        self._dispatch(chat=path == _CHAT, post=True)

    def _dispatch(self, *, chat: bool, post: bool) -> None:
        start = time.monotonic()
        timestamp = _now()
        self._sent = False
        self._status = 500
        self._usage = EventUsage()
        self._wait_ms = 0.0
        caller = "anonymous"
        priority = self.server.config.priority(caller)
        model = ""
        try:
            names = self.headers.get_all("X-Spark-Caller", [])
            if len(names) > 1 or (names and not CALLER.fullmatch(names[0].strip())):
                self._error(400, "invalid X-Spark-Caller")
                return
            if names:
                caller = names[0].strip()
                priority = self.server.config.priority(caller)
            body = None
            stream = False
            if post:
                try:
                    payload = self._payload()
                    if payload is None:
                        return
                    route_request(payload, priority, self.server.config, chat=chat)
                    model = payload["model"]
                    stream = payload.get("stream", False)
                    body = json.dumps(
                        payload, allow_nan=False, ensure_ascii=False, separators=(",", ":")
                    ).encode()
                    del payload
                except (ValueError, RecursionError) as exc:
                    self._error(400, str(exc))
                    return
            self._schedule(priority, body, stream)
        except OSError:
            self._status = 499
        finally:
            if post:
                record = RequestRecord(
                    caller,
                    priority.value,
                    model,
                    self._status,
                    self._wait_ms,
                    (time.monotonic() - start) * 1000,
                    self._usage.prompt_tokens,
                    self._usage.completion_tokens,
                    timestamp,
                    _now(),
                )
                try:
                    self.server.accounting.record(record)
                except sqlite3.Error:
                    _LOG.exception("failed to write accounting record")

    def _payload(self) -> dict[str, Any] | None:
        if self.headers.get("Transfer-Encoding") is not None:
            raise ValueError("expected Content-Length, chunked requests are unsupported")
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            self._error(411, "Content-Length required")
            return None
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            raise ValueError("invalid Content-Length")
        length = int(lengths[0])
        if length > self.server.config.max_request_bytes:
            self._error(413, "request body too large")
            return None
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("incomplete request body")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
        return payload

    def _schedule(self, priority: Priority, body: bytes | None, stream: bool) -> None:
        arrived = time.monotonic()
        try:
            with self.server.scheduler.slot(priority):
                self._wait_ms = (time.monotonic() - arrived) * 1000
                self._forward(body, stream)
        except (QueueFull, QueueTimeout) as exc:
            self._wait_ms = (time.monotonic() - arrived) * 1000
            if isinstance(exc, QueueFull):
                self._error(429, "request queue full", retry=True)
            else:
                self._error(504, "queue wait timed out")
        except (OSError, http.client.HTTPException, ValueError):
            # Once SSE headers are sent, close the stream without adding a JSON error.
            if not self._sent:
                self._error(502, "upstream unavailable")
            elif self._status != 499:
                self._status = 502

    def _forward(self, body: bytes | None, stream: bool) -> None:
        headers = {
            key: self.headers[key] for key in ("Authorization", "Accept") if key in self.headers
        }
        with self.server.upstream.request(self.path, body, headers) as response:
            if response.status >= 500:
                self._error(502, "upstream server error")
                return
            content_type = response.getheader("Content-Type") or (
                "text/event-stream" if stream else "application/json"
            )
            events = content_type.partition(";")[0].strip().lower() == "text/event-stream"
            if events and response.status < 400:
                self._headers(response, content_type)
                while chunk := response.read1(65536):
                    self._write(chunk)
                    self._usage.feed(chunk)
                self._usage.finish()
                if response.length:
                    raise http.client.IncompleteRead(b"")
            else:
                result = read_body(response, _MAX_RESPONSE)
                self._usage.collect(result)
                self._headers(response, content_type, len(result))
                self._write(result)

    def _headers(
        self,
        response: http.client.HTTPResponse,
        content_type: str,
        length: int | None = None,
    ) -> None:
        self._status = response.status
        self._sent = True
        self.send_response(response.status)
        self.send_header("Content-Type", content_type)
        for key in ("Cache-Control", "X-Request-Id", "Retry-After", "Content-Encoding"):
            if value := response.getheader(key):
                self.send_header(key, value)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Connection", "close")
        self.end_headers()

    def _write(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except OSError:
            self._status = 499
            raise

    def _error(self, status: int, message: str, *, retry: bool = False) -> None:
        data = json.dumps({"error": {"message": message, "code": status}}).encode()
        self._status = status
        self._sent = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        if retry:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self._write(data)
