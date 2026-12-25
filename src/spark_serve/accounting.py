"""Per-request metadata only. Prompts, completions and headers are never stored."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import TypedDict


@dataclass(frozen=True)
class RequestRecord:
    caller: str
    priority: str
    model: str
    status: int
    queue_wait_ms: float
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    started_at: str
    finished_at: str


class CallerStats(TypedDict):
    caller: str
    requests: int
    errors: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_queue_wait_ms: float


class Accounting:
    def __init__(self, path: Path) -> None:
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise sqlite3.OperationalError("accounting requires a WAL-capable database")
            db.execute("""
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY,
                    caller TEXT NOT NULL, priority TEXT NOT NULL, model TEXT NOT NULL,
                    status INTEGER NOT NULL, queue_wait_ms REAL NOT NULL, latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL,
                    started_at TEXT NOT NULL, finished_at TEXT NOT NULL
                )
            """)

    def record(self, request: RequestRecord) -> None:
        # A connection belongs to just one handler thread, even under heavy contention.
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute(
                """
                INSERT INTO requests (
                    caller, priority, model, status, queue_wait_ms, latency_ms,
                    prompt_tokens, completion_tokens, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                astuple(request),
            )

    def stats(self) -> list[CallerStats]:
        return read_stats(self.path)


def read_stats(path: Path) -> list[CallerStats]:
    """Read a consistent snapshot, with nearest-rank percentiles and no schema writes."""
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            WITH ranked AS (
                SELECT caller, status, prompt_tokens, completion_tokens, latency_ms, queue_wait_ms,
                       row_number() OVER (PARTITION BY caller ORDER BY latency_ms) AS pos,
                       count(*) OVER (PARTITION BY caller) AS n
                FROM requests
            )
            SELECT caller, count(*) AS requests, sum(status >= 400) AS errors,
                   sum(prompt_tokens) AS prompt_tokens, sum(completion_tokens) AS completion_tokens,
                   sum(prompt_tokens + completion_tokens) AS total_tokens,
                   round(avg(latency_ms), 3) AS avg_latency_ms,
                   round(max(CASE WHEN pos = (n+1)/2 THEN latency_ms END), 3) AS p50_latency_ms,
                   round(max(CASE WHEN pos = (n*95+99)/100 THEN latency_ms END), 3) AS p95_latency_ms,
                   round(avg(queue_wait_ms), 3) AS avg_queue_wait_ms
            FROM ranked GROUP BY caller ORDER BY caller
        """)
        return [
            CallerStats(
                caller=row["caller"],
                requests=row["requests"],
                errors=row["errors"],
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
                avg_latency_ms=row["avg_latency_ms"],
                p50_latency_ms=row["p50_latency_ms"],
                p95_latency_ms=row["p95_latency_ms"],
                avg_queue_wait_ms=row["avg_queue_wait_ms"],
            )
            for row in rows
        ]
