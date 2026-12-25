from __future__ import annotations

import http.client
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace

import pytest

from spark_serve.proxy import ProxyServer
from spark_serve.routing import ProxyConfig

from .support import CHAT, FIRST, LAST, MockUpstream, running, send, until


def test_models(proxy: ProxyServer, upstream: MockUpstream) -> None:
    response = send(proxy, get=True, path="/v1/models")
    assert response.status == 200
    assert response.json()["data"][0]["id"] == "model"
    assert response.headers["X-Request-Id"] == "test-id"
    assert upstream.state.seen[0].authorization == "test-value"
    assert upstream.state.seen[0].caller is None
    assert proxy.accounting.stats() == []


def test_priority_and_fifo(proxy: ProxyServer, upstream: MockUpstream) -> None:
    jobs = [
        ("worker", "b1"),
        ("digest", "c1"),
        ("worker", "b2"),
        ("console", "i1"),
        ("recap", "c2"),
        ("console", "i2"),
    ]
    with ThreadPoolExecutor(max_workers=7) as pool:
        first = pool.submit(send, proxy, "worker", "hold")
        until(lambda: upstream.state.users() == ["hold"])
        pending = []
        for index, (caller, name) in enumerate(jobs, start=1):
            pending.append(pool.submit(send, proxy, caller, name))

            def queued(expected: int = index) -> bool:
                return proxy.scheduler.queued == expected

            until(queued)
        assert proxy.scheduler.active == 1
        assert upstream.state.users() == ["hold"]
        upstream.state.hold.set()
        assert first.result(timeout=3).status == 200
        for future in pending:
            assert future.result(timeout=3).status == 200
    assert upstream.state.users() == ["hold", "i1", "i2", "c1", "c2", "b1", "b2"]
    assert upstream.state.peak == 1
    until(lambda: sum(s["requests"] for s in proxy.accounting.stats()) == 7)
    assert all(s["avg_queue_wait_ms"] > 0 for s in proxy.accounting.stats())


def test_concurrency_and_backpressure(config: ProxyConfig, upstream: MockUpstream) -> None:
    server = ProxyServer(replace(config, max_in_flight=2, max_queue=1))
    with running(server), ThreadPoolExecutor(max_workers=3) as pool:
        held = [pool.submit(send, server, "worker", f"hold-{i}") for i in range(2)]
        until(lambda: len(upstream.state.users()) == 2)
        waiting = pool.submit(send, server, "digest", "next")
        until(lambda: server.scheduler.queued == 1)
        full = send(server, "console", "reject")
        assert full.status == 429
        assert int(full.headers["Retry-After"]) >= 1
        assert full.json()["error"]["code"] == 429
        assert server.scheduler.active == 2
        assert upstream.state.peak == 2
        upstream.state.hold.set()
        for future in [*held, waiting]:
            assert future.result(timeout=3).status == 200
        assert "reject" not in upstream.state.users()
        assert upstream.state.users()[-1] == "next"
    by_name = {item["caller"]: item for item in server.accounting.stats()}
    assert by_name["console"]["errors"] == 1
    assert by_name["worker"]["total_tokens"] == 20


def test_queue_timeout_removes_waiter(config: ProxyConfig, upstream: MockUpstream) -> None:
    server = ProxyServer(replace(config, queue_timeout_s=0.05))
    with running(server), ThreadPoolExecutor(max_workers=1) as pool:
        held = pool.submit(send, server, "console", "hold")
        until(lambda: upstream.state.users() == ["hold"])
        response = send(server, "worker", "expired")
        assert response.status == 504
        assert response.json()["error"]["code"] == 504
        assert server.scheduler.queued == 0
        upstream.state.hold.set()
        assert held.result(timeout=2).status == 200
        assert send(server, "console", "after").status == 200
    assert upstream.state.users() == ["hold", "after"]
    worker = next(item for item in server.accounting.stats() if item["caller"] == "worker")
    assert worker["errors"] == 1
    assert worker["avg_queue_wait_ms"] >= 45


def test_sse_is_live_and_holds_slot_until_eof(
    proxy: ProxyServer, upstream: MockUpstream
) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=3)
    with closing(conn), ThreadPoolExecutor(max_workers=1) as pool:
        conn.request(
            "POST",
            CHAT,
            json.dumps({"model": "model", "stream": True, "user": "sse"}),
            headers={"X-Spark-Caller": "worker"},
        )
        with conn.getresponse() as response:
            assert response.status == 200
            assert response.getheader("Content-Type") == "text/event-stream; charset=utf-8"
            assert response.getheader("Cache-Control") == "no-cache"
            assert response.getheader("Transfer-Encoding") is None
            assert response.read(len(FIRST)) == FIRST
            assert not upstream.state.finish_stream.is_set()
            next_request = pool.submit(send, proxy, "console", "next")
            until(lambda: proxy.scheduler.queued == 1)
            assert not next_request.done()
            assert upstream.state.users() == ["sse"]
            upstream.state.finish_stream.set()
            assert response.read() == LAST
            assert next_request.result(timeout=3).status == 200
    until(lambda: len(proxy.accounting.stats()) == 2)
    stream = next(item for item in proxy.accounting.stats() if item["caller"] == "worker")
    assert stream["prompt_tokens"] == 13
    assert stream["completion_tokens"] == 7


@pytest.mark.parametrize(
    ("caller", "model", "routed", "thinking", "tokens"),
    [
        ("digest", "model", "model-nothink", False, 50),
        ("recap", "model-thinking", "model-nothink", False, 50),
        ("digest", "adapter", "adapter", False, 50),
        ("worker", "model-nothink", "model-nothink", False, 90),
        ("console", "model-thinking", "model-thinking", True, 90),
        ("console", "model", "model", True, 90),
    ],
)
def test_chat_policy(
    proxy: ProxyServer,
    upstream: MockUpstream,
    caller: str,
    model: str,
    routed: str,
    thinking: bool,
    tokens: int,
) -> None:
    response = send(
        proxy,
        caller,
        data={
            "model": model,
            "max_tokens": 90,
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"enable_thinking": True, "preserve": 1},
        },
    )
    assert response.status == 200
    payload = upstream.state.seen[0].payload
    assert payload["model"] == routed
    assert payload["messages"][0]["content"] == "Hello"
    assert payload["chat_template_kwargs"] == {"enable_thinking": thinking, "preserve": 1}
    assert payload["max_tokens"] == tokens


def test_default_cap_and_explicit_smaller_cap(
    proxy: ProxyServer, upstream: MockUpstream
) -> None:
    assert send(proxy, "digest").status == 200
    assert send(proxy, "digest", data={"max_tokens": 9}).status == 200
    assert send(proxy, "recap", data={"max_completion_tokens": 70}).status == 200
    first, second, third = upstream.state.seen
    assert first.payload["max_tokens"] == 50
    assert first.payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert second.payload["max_tokens"] == 9
    assert third.payload["max_completion_tokens"] == 50
    assert "max_tokens" not in third.payload


def test_text_completions_and_unknown_caller(
    proxy: ProxyServer, upstream: MockUpstream
) -> None:
    result = send(proxy, "digest", path="/v1/completions", data={"prompt": "Test"})
    assert result.json()["usage"]["completion_tokens"] == 2
    request = upstream.state.seen[0]
    assert request.path == "/v1/completions"
    assert request.payload["prompt"] == "Test"
    assert "chat_template_kwargs" not in request.payload
    assert request.payload["max_tokens"] == 50
    assert send(proxy, None, "no-usage").status == 200
    assert send(proxy, "unlisted").status == 200
    until(lambda: len(proxy.accounting.stats()) == 3)
    with closing(sqlite3.connect(proxy.config.database)) as db:
        rows = db.execute(
            "SELECT caller, priority, prompt_tokens, status FROM requests ORDER BY caller"
        ).fetchall()
    assert rows == [
        ("anonymous", "batch", 0, 200),
        ("digest", "compaction", 8, 200),
        ("unlisted", "batch", 8, 200),
    ]


def test_upstream_errors_release_slot(proxy: ProxyServer, upstream: MockUpstream) -> None:
    upstream.state.complete_status = 503
    response = send(proxy)
    assert response.status == 502
    assert response.json()["error"]["code"] == 502
    upstream.state.complete_status = 200
    assert send(proxy, user="drop").status == 502
    bad = send(proxy, user="invalid")
    assert bad.status == 400
    assert bad.json()["error"] == "bad input"
    assert send(proxy).status == 200
    until(lambda: sum(s["requests"] for s in proxy.accounting.stats()) == 4)
    assert proxy.accounting.stats()[0]["errors"] == 3


@pytest.mark.parametrize(
    "raw",
    [
        b"oops",
        b"[]",
        b"{}",
        b'{"model":"x","stream":"yes"}',
        b'{"model":"x","max_tokens":-1}',
        b'{"model":"x","chat_template_kwargs":[]}',
    ],
)
def test_bad_requests(proxy: ProxyServer, upstream: MockUpstream, raw: bytes) -> None:
    response = send(proxy, "digest", raw=raw)
    assert response.status == 400
    assert "message" in response.json()["error"]
    assert not upstream.state.seen


def test_size_caller_and_path(config: ProxyConfig, upstream: MockUpstream) -> None:
    server = ProxyServer(replace(config, max_request_bytes=10))
    with running(server):
        assert send(server, "name with spaces").status == 400
        assert send(server, path="/other").status == 404
        assert send(server, get=True, path=CHAT).status == 404
        assert send(server).status == 413
        assert not upstream.state.seen


def test_truncated_upstream_and_interrupted_stream(proxy: ProxyServer) -> None:
    truncated = send(proxy, user="truncated")
    assert truncated.status == 502
    assert truncated.json()["error"]["code"] == 502
    stream = send(proxy, user="cut-stream", data={"stream": True})
    assert stream.status == 200
    assert stream.body == FIRST
    assert send(proxy).status == 200
    until(lambda: sum(s["requests"] for s in proxy.accounting.stats()) == 3)
    with closing(sqlite3.connect(proxy.config.database)) as db:
        statuses = db.execute("SELECT status FROM requests ORDER BY status").fetchall()
    assert statuses == [(200,), (502,), (502,)]


def test_bad_model_names_do_not_reach_engine(
    proxy: ProxyServer, upstream: MockUpstream
) -> None:
    for name in ["message\ncontent", "\ud800"]:
        result = send(proxy, data={"model": name})
        assert result.status == 400
    assert upstream.state.seen == []
    until(lambda: sum(s["errors"] for s in proxy.accounting.stats()) == 2)


def test_forward_prefix_and_preserve_usage(config: ProxyConfig, upstream: MockUpstream) -> None:
    base = upstream.url.removesuffix("/v1") + "/engine/v1/"
    server = ProxyServer(replace(config, upstream=base))
    with running(server):
        response = send(server, "digest", path=CHAT + "?source=local")
        assert response.status == 200
        assert response.json()["usage"] == {"prompt_tokens": 8, "completion_tokens": 2}
        assert upstream.state.seen[0].path == "/engine/v1/chat/completions?source=local"
    with closing(sqlite3.connect(config.database)) as db:
        row = db.execute(
            "SELECT model, priority, started_at, finished_at FROM requests"
        ).fetchone()
        assert row[:2] == ("model-nothink", "compaction")
        assert row[2] <= row[3]


def test_upstream_inactivity_returns_502(config: ProxyConfig, upstream: MockUpstream) -> None:
    server = ProxyServer(replace(config, upstream_timeout_s=0.2))
    with running(server):
        response = send(server, "console", "stall")
        assert response.status == 502
        assert response.json()["error"]["code"] == 502
        upstream.state.hold.set()
        assert send(server).status == 200
    assert server.accounting.stats()[0]["errors"] == 1


def test_mixed_streams_and_completions_under_load(
    config: ProxyConfig, upstream: MockUpstream
) -> None:
    server = ProxyServer(replace(config, max_in_flight=3, max_queue=18))
    upstream.state.finish_stream.set()

    def run(index: int) -> int:
        caller = ("console", "worker", "digest")[index % 3]
        return send(server, caller, f"job-{index}", data={"stream": index % 4 == 0}).status

    with running(server), ThreadPoolExecutor(max_workers=12) as pool:
        assert list(pool.map(run, range(48))) == [200] * 48
    assert server.scheduler.active == server.scheduler.queued == 0
    assert len(upstream.state.users()) == 48
    stats = server.accounting.stats()
    assert len(stats) == 3
    for row in stats:
        assert row["requests"] == 16
        assert row["errors"] == 0
        assert row["total_tokens"] == 200
