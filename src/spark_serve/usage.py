"""Extract optional usage metadata without buffering a whole event stream."""

from __future__ import annotations

import json


class Usage:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def collect(self, raw: bytes) -> None:
        try:
            obj = json.loads(raw)
        except (ValueError, RecursionError):
            return
        if not isinstance(obj, dict) or not isinstance(usage := obj.get("usage"), dict):
            return
        for name in ("prompt_tokens", "completion_tokens"):
            value = usage.get(name)
            if type(value) is int and 0 <= value < 2**62:
                setattr(self, name, value)


class EventUsage(Usage):
    """Handle split UTF-8, CR/LF, comments and multiple data lines per SSE event."""

    _limit = 1024**2

    def __init__(self) -> None:
        super().__init__()
        self._partial = b""
        self._data = bytearray()
        self._skip = False
        self._cr = False

    def feed(self, chunk: bytes) -> None:
        if self._cr and chunk.startswith(b"\n"):
            chunk = chunk[1:]
        self._cr = chunk.endswith(b"\r")
        parts = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
        parts[0] = self._partial + parts[0]
        self._partial = parts.pop()
        for line in parts:
            if not line:
                self._finish_event()
            elif line.startswith(b"data:") and not self._skip:
                if len(self._data) + len(line) > self._limit:
                    self._skip = True
                else:
                    self._data.extend(line[5:].removeprefix(b" ") + b"\n")
        if len(self._partial) > self._limit:
            self._partial = b"!"
            self._skip = True

    def _finish_event(self) -> None:
        if not self._skip and self._data and self._data.strip() != b"[DONE]":
            self.collect(bytes(self._data))
        self._data.clear()
        self._skip = False

    def finish(self) -> None:
        self.feed(b"\n\n")
