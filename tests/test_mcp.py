from __future__ import annotations

import io
import json
import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from spark_serve import mcp
from spark_serve.accounting import Accounting, RequestRecord
from spark_serve.cli import main
from spark_serve.health import run_canary
from spark_serve.routing import ProxyConfig

from .support import HEALTHY, MockUpstream


def call(
    config: ProxyConfig,
    directory: Path,
    tool: str,
    args: dict[str, object] | None = None,
) -> dict[str, Any]:
    request = {
        "jsonrpc": "2.0",
        "id": "test",
        "method": "tools/call",
        "params": {"name": f"spark_serve_{tool}", "arguments": args or {}},
    }
    reply = mcp.handle(request, config, directory)
    assert reply is not None
    assert reply["jsonrpc"] == "2.0" and reply["id"] == "test"
    return reply


def test_read_only_tools(
    config: ProxyConfig,
    tmp_path: Path,
    upstream: MockUpstream,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert main(["init", str(tmp_path)]) == 0
    (tmp_path / "unrelated.json").write_text("{}")
    (tmp_path / "linked.toml").symlink_to(tmp_path / "profile.toml")
    before = set(tmp_path.iterdir())
    monkeypatch.setattr(
        mcp,
        "run_canary",
        partial(run_canary, memory_reader=lambda: HEALTHY, swap_reader=lambda: {1: 0}),
    )
    files = call(config, tmp_path, "list_profiles")
    assert json.loads(files["result"]["content"][0]["text"]) == ["profile.toml"]
    command = call(
        config, tmp_path, "render_profile", {"profile": "profile.toml", "format": "docker"}
    )
    assert "docker run" in command["result"]["content"][0]["text"]
    assert call(config, tmp_path, "stats")["result"]["content"][0]["text"] == "[]"
    health = call(config, tmp_path, "health")
    assert json.loads(health["result"]["content"][0]["text"])["status"] == "ok"
    assert [item.path for item in upstream.state.seen] == ["/v1/models"]
    assert set(tmp_path.iterdir()) == before
    assert not config.database.exists()


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("launch", {}),
        ("stats", {"database": "other.db"}),
        ("health", {"upstream": "other"}),
        ("render_profile", {"profile": "../profile.toml"}),
        ("render_profile", {"profile": "config.toml"}),
        ("render_profile", {"profile": "profile.toml", "format": "bad"}),
        ("render_profile", {}),
    ],
)
def test_invalid_tool_requests(tmp_path: Path, tool: str, args: dict[str, object]) -> None:
    assert main(["init", str(tmp_path)]) == 0
    assert call(ProxyConfig(), tmp_path, tool, args)["error"]["code"] == -32602


def test_protocol_errors_do_not_break_stream(tmp_path: Path) -> None:
    source = io.StringIO(
        'invalid\n[]\n{"jsonrpc":"2.0","method":"unknown","id":1}\n'
        '{"jsonrpc":"2.0","method":"tools/list","id":2,"params":[]}\n'
        '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
        '{"jsonrpc":"2.0","method":"ping","id":3}\n'
    )
    sink = io.StringIO()
    mcp.serve_stdio(ProxyConfig(), tmp_path, source, sink)
    responses = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert [reply["error"]["code"] for reply in responses[:-1]] == [
        -32700,
        -32600,
        -32601,
        -32602,
    ]
    assert responses[-1] == {"jsonrpc": "2.0", "id": 3, "result": {}}


def test_stats_sees_committed_wal_rows_only(tmp_path: Path) -> None:
    config = ProxyConfig(database=tmp_path / "live.db")
    db = Accounting(config.database)
    record = RequestRecord("worker", "batch", "model", 200, 0, 2.5, 3, 6, "start", "end")
    with closing(sqlite3.connect(config.database)) as writer:
        writer.execute("SELECT count(*) FROM requests").fetchone()
        db.record(record)
        writer.execute("UPDATE requests SET status = 500")
        before = writer.total_changes
        rows = json.loads(call(config, tmp_path, "stats")["result"]["content"][0]["text"])
        assert rows[0]["errors"] == 0
        assert rows[0]["total_tokens"] == 9
        assert writer.total_changes == before
        writer.commit()
        rows = json.loads(call(config, tmp_path, "stats")["result"]["content"][0]["text"])
        assert rows[0]["errors"] == 1
