from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from spark_serve.accounting import Accounting, RequestRecord, read_stats
from spark_serve.usage import EventUsage, Usage

from .support import FIRST, LAST


def test_wal_stats_and_percentiles(tmp_path: Path) -> None:
    path = tmp_path / "usage space.sqlite"
    assert read_stats(path) == []
    assert not path.exists()
    db = Accounting(path)

    def write(index: int) -> None:
        db.record(
            RequestRecord(
                "worker" if index else "console",
                "batch" if index else "interactive",
                "model",
                502 if index == 13 else 200,
                index * 0.5,
                index,
                3,
                5,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:01+00:00",
            )
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(write, range(21)))
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert conn.execute("SELECT count(*) FROM requests").fetchone() == (21,)
    console, worker = db.stats()
    assert console["requests"] == 1
    assert console["p95_latency_ms"] == 0
    assert worker == {
        "caller": "worker",
        "requests": 20,
        "errors": 1,
        "prompt_tokens": 60,
        "completion_tokens": 100,
        "total_tokens": 160,
        "avg_latency_ms": 10.5,
        "avg_queue_wait_ms": 5.25,
        "p50_latency_ms": 10,
        "p95_latency_ms": 19,
    }
    assert read_stats(path) == db.stats()


def test_incremental_usage_every_byte() -> None:
    counter = EventUsage()
    for byte in FIRST + LAST:
        counter.feed(bytes([byte]))
    counter.finish()
    assert counter.prompt_tokens == 13
    assert counter.completion_tokens == 7


def test_invalid_usage_values_ignored() -> None:
    usage = Usage()
    for data in [
        b"no-json",
        b"[]",
        b'{"usage":null}',
        b'{"usage":{"prompt_tokens":true}}',
        b'{"usage":{"prompt_tokens":-1,"completion_tokens":1e10}}',
    ]:
        usage.collect(data)
    assert usage.prompt_tokens == usage.completion_tokens == 0


def test_sse_skips_huge_event_and_handles_final_line() -> None:
    usage = EventUsage()
    usage.feed(b"data:" + b"x" * (1024**2 + 1))
    usage.feed(b'\n\ndata: {"usage": {"prompt_tokens": 5}}')
    usage.finish()
    assert usage.prompt_tokens == 5
