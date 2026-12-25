"""HTTP transport shared by the canary and proxy."""

from __future__ import annotations

import http.client
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

from .config import check_text


def read_body(response: http.client.HTTPResponse, limit: int) -> bytes:
    if response.length is not None and response.length > limit:
        raise ValueError("upstream response too large")
    data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("upstream response too large")
    if response.length:
        raise ValueError("truncated upstream response")
    return data


class Upstream:
    def __init__(self, base: str, timeout_s: float) -> None:
        check_text("upstream", base)
        url = urlsplit(base)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or url.port == 0
            or not base.isascii()
            or " " in base
        ):
            raise ValueError(
                "upstream must be an HTTP(S) URL without credentials, query or fragment"
            )
        self._connection = (
            http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        )
        self._host = url.hostname
        self._port = url.port
        self._prefix = url.path.rstrip("/").removesuffix("/v1")
        self._timeout = timeout_s

    @contextmanager
    def request(
        self,
        path: str,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Iterator[http.client.HTTPResponse]:
        conn = self._connection(self._host, self._port, timeout=self._timeout)
        sent = {"Accept-Encoding": "identity", "Connection": "close", **(headers or {})}
        if body is not None:
            sent["Content-Type"] = "application/json"
        try:
            conn.request("GET" if body is None else "POST", self._prefix + path, body, sent)
            with conn.getresponse() as response:
                yield response
        finally:
            conn.close()

    def json(self, path: str, payload: dict[str, object] | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode()
        with self.request(path, body) as response:
            if response.status != 200:
                raise ValueError(f"upstream returned HTTP {response.status}")
            document = json.loads(read_body(response, 4 * 1024**2))
            if not isinstance(document, dict):
                raise ValueError("expected an upstream JSON object")
            return document
