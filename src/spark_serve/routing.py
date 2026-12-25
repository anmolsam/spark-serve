"""Caller policy and edits to OpenAI-compatible request bodies."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .config import (
    check_int,
    check_keys,
    check_listen,
    check_number,
    check_table,
    check_text,
    load_settings,
)
from .profiles import Profile, load_profile
from .scheduler import Priority
from .transport import Upstream

CALLER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,127}")


@dataclass(frozen=True)
class ProxyConfig:
    upstream: str = "http://127.0.0.1:8000/v1"
    host: str = "127.0.0.1"
    port: int = 8080
    database: Path = Path("usage.sqlite")
    max_in_flight: int = 2
    max_queue: int = 64
    queue_timeout_s: float = 90
    aging_s: float = 20
    upstream_timeout_s: float = 180
    max_request_bytes: int = 16 * 1024**2
    compaction_max_tokens: int | None = None
    callers: Mapping[str, str] = field(default_factory=dict)
    default_priority: str = "batch"
    profile: Profile | None = None

    def __post_init__(self) -> None:
        check_listen(self.host, self.port, ephemeral=True)
        check_int("max_in_flight", self.max_in_flight)
        check_int("max_queue", self.max_queue, 0)
        check_int("max_request_bytes", self.max_request_bytes)
        check_number("queue_timeout_s", self.queue_timeout_s)
        check_number("aging_s", self.aging_s)
        check_number("upstream_timeout_s", self.upstream_timeout_s)
        Upstream(self.upstream, self.upstream_timeout_s)
        if self.compaction_max_tokens is not None:
            check_int("compaction_max_tokens", self.compaction_max_tokens)
        check_table("callers", self.callers)
        for caller, priority in self.callers.items():
            if not CALLER.fullmatch(caller):
                raise ValueError(f"invalid caller name: {caller}")
            Priority.parse(priority)
        Priority.parse(self.default_priority)
        object.__setattr__(self, "callers", MappingProxyType(dict(self.callers)))

    def priority(self, caller: str) -> Priority:
        return Priority.parse(self.callers.get(caller, self.default_priority))


def load_config(path: str | Path) -> ProxyConfig:
    source = Path(path)
    data = load_settings(source)
    check_keys(data, {item.name for item in fields(ProxyConfig)})
    database = data.get("database", "usage.sqlite")
    check_text("database", database)
    data["database"] = source.parent / database
    if "profile" in data:
        check_text("profile", data["profile"])
        data["profile"] = load_profile(source.parent / data["profile"])
    return ProxyConfig(**data)


def route_request(
    payload: dict[str, Any],
    priority: Priority,
    config: ProxyConfig,
    *,
    chat: bool,
) -> None:
    """Apply policy in-place to this request only."""
    model = payload.get("model", "")
    check_text("model", model)
    if not isinstance(payload.get("stream", False), bool):
        raise ValueError("stream must be a boolean")

    profile = config.profile
    compact = priority is Priority.COMPACTION
    if compact and (cap := config.compaction_max_tokens) is not None:
        keys = [key for key in ("max_tokens", "max_completion_tokens") if key in payload]
        for key in keys or ["max_tokens"]:
            limit = payload.get(key)
            if limit is not None:
                check_int(key, limit)
            payload[key] = cap if limit is None else min(limit, cap)
    if not chat:
        return

    thinking: bool | None = False if compact else None
    if profile and model in profile.aliases:
        if compact and profile.nothink_alias:
            payload["model"] = profile.nothink_alias
        elif model == profile.nothink_alias:
            thinking = False
        elif model == profile.thinking_alias and not compact:
            thinking = True
    if thinking is not None:
        kwargs = payload.get("chat_template_kwargs")
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        payload["chat_template_kwargs"] = {**kwargs, "enable_thinking": thinking}
