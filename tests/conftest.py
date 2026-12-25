from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from spark_serve.profiles import Profile
from spark_serve.proxy import ProxyServer
from spark_serve.routing import ProxyConfig

from .local_http import enable_local_http
from .support import MockUpstream, running


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> Iterator[MockUpstream]:
    enable_local_http(monkeypatch)
    server = MockUpstream()
    with running(server):
        try:
            yield server
        finally:
            server.state.hold.set()
            server.state.finish_stream.set()


@pytest.fixture
def config(upstream: MockUpstream, tmp_path: Path) -> ProxyConfig:
    return ProxyConfig(
        upstream=upstream.url,
        port=0,
        database=tmp_path / "requests.sqlite",
        max_in_flight=1,
        max_queue=8,
        queue_timeout_s=4,
        aging_s=30,
        callers={
            "console": "interactive",
            "digest": "compaction",
            "recap": "summary",
            "worker": "batch",
        },
        compaction_max_tokens=50,
        profile=Profile(
            "example/reasoning-35b",
            "model",
            thinking_alias="model-thinking",
            nothink_alias="model-nothink",
        ),
    )


@pytest.fixture
def proxy(config: ProxyConfig) -> Iterator[ProxyServer]:
    server = ProxyServer(config)
    with running(server):
        yield server
