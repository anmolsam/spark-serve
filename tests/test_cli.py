from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
from functools import partial
from pathlib import Path

import pytest

from spark_serve import cli
from spark_serve.cli import main
from spark_serve.health import run_canary
from spark_serve.memory import GIB
from spark_serve.preflight import run_preflight
from spark_serve.proxy import ProxyServer
from spark_serve.routing import load_config

from .support import HEALTHY, MockUpstream, send


def test_init_and_render(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = tmp_path / "demo"
    assert main(["init", str(directory)]) == 0
    config = load_config(directory / "config.toml")
    assert config.profile is not None
    assert config.profile.model == "example/reasoning-35b"
    profile = directory / "profile.toml"
    output = directory / "start.sh"
    assert main(["render", str(profile), "-o", str(output)]) == 0
    assert output.stat().st_mode & stat.S_IXUSR
    assert output.read_text().startswith("#!/bin/sh\nset -eu\nexec vllm")
    capsys.readouterr()
    assert main(["render", str(profile), "--format", "docker"]) == 0
    assert capsys.readouterr().out.startswith("docker run --rm --gpus all --ipc=host")
    profile.write_text("edited")
    assert main(["init", str(directory)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert profile.read_text() == "edited"
    assert main(["render", str(profile)]) == 2
    assert "profile.toml" in capsys.readouterr().err


@pytest.mark.parametrize("available", [True, False])
def test_preflight_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    available: bool,
) -> None:
    assert main(["init", str(tmp_path)]) == 0
    capsys.readouterr()
    command = ["preflight", str(tmp_path / "profile.toml"), "--cache-dir", str(tmp_path)]
    monkeypatch.setattr(
        cli,
        "run_preflight",
        partial(
            run_preflight,
            memory_reader=lambda: HEALTHY,
            disk_reader=lambda path: 100 * GIB,
            port_reader=lambda host, port: available,
        ),
    )
    assert main(command + ["--json"]) == int(not available)
    status = "pass" if available else "fail"
    assert json.loads(capsys.readouterr().out)["status"] == status
    assert main(command) == int(not available)
    assert f"Overall {status}" in capsys.readouterr().out


def test_proxy_cli_and_stats(
    tmp_path: Path,
    upstream: MockUpstream,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "http.json"
    config.write_text(json.dumps({"upstream": upstream.url, "port": 0, "database": "data.db"}))
    serve = ProxyServer.serve_forever

    def serve_one(server: ProxyServer) -> None:
        thread = threading.Thread(target=serve, args=(server, 0.01))
        thread.start()
        try:
            assert send(server, "test-client").status == 200
        finally:
            server.shutdown()
            thread.join(timeout=2)
            assert not thread.is_alive()

    monkeypatch.setattr(ProxyServer, "serve_forever", serve_one)
    assert main(["proxy", "--config", str(config)]) == 0
    assert "Listening" in capsys.readouterr().err
    assert main(["stats", "--config", str(config), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["caller"] == "test-client"
    assert rows[0]["total_tokens"] == 10
    assert main(["stats", "--db", str(tmp_path / "data.db")]) == 0
    assert "test-client  1 0 8 2 10" in capsys.readouterr().out


def test_canary_cli(
    upstream: MockUpstream,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli,
        "run_canary",
        partial(run_canary, memory_reader=lambda: HEALTHY, swap_reader=lambda: {10: 0}),
    )
    args = [
        "canary",
        "--upstream",
        upstream.url,
        "--model",
        "model",
        "--max-latency-ms",
        "5000",
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
    upstream.state.complete_status = 503
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "fail"
    assert main([*args, "--min-available-gib", "-1"]) == 2
    assert "min_available_gib" in capsys.readouterr().err


def test_python_module_stdio(tmp_path: Path) -> None:
    assert main(["init", str(tmp_path)]) == 0
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "spark_serve_list_profiles"},
        },
        {"jsonrpc": "2.0", "id": 4, "method": "ping"},
    ]
    result = subprocess.run(
        [sys.executable, "-m", "spark_serve", "mcp", "--config", str(tmp_path / "config.toml")],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        input="".join(json.dumps(message) + "\n" for message in messages),
        capture_output=True,
        check=True,
        text=True,
        timeout=10,
    )
    assert result.stderr == ""
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    assert [reply["id"] for reply in replies] == [1, 2, 3, 4]
    assert replies[0]["result"]["protocolVersion"] == "2025-03-26"
    assert len(replies[1]["result"]["tools"]) == 4
    assert json.loads(replies[2]["result"]["content"][0]["text"]) == ["profile.toml"]
    assert replies[3]["result"] == {}


@pytest.mark.parametrize("format", ["shell", "docker"])
def test_launch_commands_execute_with_literal_arguments(tmp_path: Path, format: str) -> None:
    # Only the local argument recorder is visible on PATH.
    command = "vllm" if format == "shell" else "docker"
    recorder = tmp_path / command
    recorder.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    recorder.chmod(0o700)
    adapter = "adapters/one's file $name; echo unexpected"
    source = tmp_path / "profile.json"
    source.write_text(
        json.dumps(
            {
                "model": "example/fast-3b",
                "served_model_name": "fast",
                "enable_lora": True,
                "lora_modules": {"editor": adapter},
            }
        )
    )
    target = tmp_path / "launch"
    assert main(["render", str(source), "--format", format, "--output", str(target)]) == 0
    result = subprocess.run(
        [str(target)] if format == "shell" else target.read_text(),
        shell=format == "docker",
        env={"PATH": str(tmp_path)},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
    )
    arguments = result.stdout.splitlines()
    assert arguments[0] == ("serve" if format == "shell" else "run")
    assert arguments[arguments.index("serve") + 1] == "example/fast-3b"
    assert arguments[-2:] == ["--lora-modules", "editor=" + adapter]
