"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import stat
import sys
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

from . import __version__
from .accounting import read_stats
from .checks import Report
from .health import Thresholds, run_canary
from .mcp import serve_stdio
from .preflight import run_preflight
from .profiles import load_profile
from .proxy import ProxyServer
from .render import render_profile
from .routing import ProxyConfig, load_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spark-serve", description="Run and monitor local vLLM inference."
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="write example profile.toml and config.toml")
    init.add_argument("directory", type=Path, nargs="?", default=Path("."))

    render = commands.add_parser("render", help="print or write a launch command")
    render.add_argument("profile", type=Path)
    render.add_argument("--format", choices=("shell", "docker"), default="shell")
    render.add_argument("--output", "-o", type=Path)

    preflight = commands.add_parser("preflight", help="check resources before launch")
    preflight.add_argument("profile", type=Path)
    preflight.add_argument("--cache-dir", type=Path, help="filesystem used by the model cache")
    preflight.add_argument("--json", action="store_true")

    proxy = commands.add_parser("proxy", help="serve the priority proxy")
    proxy.add_argument("--config", type=Path, default=Path("config.toml"))

    canary = commands.add_parser("canary", help="probe the model API, latency, RAM and swap")
    canary.add_argument("--config", type=Path)
    canary.add_argument("--upstream", help="HTTP(S) API base URL, with or without /v1")
    canary.add_argument("--model", help="default: first advertised model")
    canary.add_argument("--timeout-s", type=float, default=15)
    canary.add_argument("--max-latency-ms", type=float, default=Thresholds.max_latency_ms)
    canary.add_argument("--min-available-gib", type=float, default=Thresholds.min_available_gib)
    canary.add_argument("--max-swap-used-gib", type=float, default=Thresholds.max_swap_used_gib)
    canary.add_argument("--max-vllm-swap-mib", type=float, default=Thresholds.max_vllm_swap_mib)

    stats = commands.add_parser("stats", help="summarize per-caller accounting")
    source = stats.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument("--db", type=Path)
    stats.add_argument("--json", action="store_true")

    mcp = commands.add_parser("mcp", help="serve read-only MCP tools on stdio")
    mcp.add_argument("--config", type=Path)
    mcp.add_argument(
        "--profiles-dir", type=Path, help="default: config directory or current directory"
    )
    return parser


def _init(directory: Path) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    names = ("profile.toml", "config.toml")
    for name in names:
        if (directory / name).exists():
            raise ValueError(f"{directory / name} already exists")
    for name in names:
        path = directory / name
        with path.open("x", encoding="utf-8") as output:
            output.write(files("spark_serve").joinpath(name).read_text(encoding="utf-8"))
        print(path)


def _print_report(result: Report, as_json: bool) -> int:
    if as_json:
        print(json.dumps(result, indent=2))
    else:
        for name, item in result["checks"].items():
            print(f"{item['status']:4}  {name:12} {item['message']}")
        print(f"Overall {result['status']}")
    return int(result["status"] == "fail")


def _stats(path: Path, as_json: bool) -> None:
    rows = read_stats(path)
    if as_json:
        print(json.dumps(rows, indent=2))
        return
    print("caller  requests errors prompt completion total avg_ms p50_ms p95_ms queue_ms")
    for row in rows:
        print(
            f"{row['caller']}  {row['requests']} {row['errors']} {row['prompt_tokens']} "
            f"{row['completion_tokens']} {row['total_tokens']} {row['avg_latency_ms']:.1f} "
            f"{row['p50_latency_ms']:.1f} {row['p95_latency_ms']:.1f} {row['avg_queue_wait_ms']:.1f}"
        )


def _run(args: argparse.Namespace) -> int:
    if args.command == "init":
        _init(args.directory)
    elif args.command == "render":
        text = render_profile(load_profile(args.profile), args.format)
        if args.output is None:
            print(text, end="")
        else:
            path: Path = args.output
            path.write_text(text, encoding="utf-8")
            if args.format == "shell":
                path.chmod(path.stat().st_mode | stat.S_IXUSR)
    elif args.command == "preflight":
        cache = args.cache_dir or Path(
            os.environ.get("HF_HUB_CACHE")
            or os.environ.get("HF_HOME")
            or Path.home() / ".cache"
        )
        return _print_report(run_preflight(load_profile(args.profile), cache), args.json)
    elif args.command == "proxy":
        with ProxyServer(load_config(args.config)) as server:
            print(
                f"Listening on {server.config.host}:{server.server_port}",
                file=sys.stderr,
                flush=True,
            )
            server.serve_forever()
    else:
        config = load_config(args.config) if args.config else ProxyConfig()
        if args.command == "stats":
            _stats(args.db or config.database, args.json)
        elif args.command == "mcp":
            root = args.profiles_dir or (args.config.parent if args.config else Path("."))
            serve_stdio(config, root, sys.stdin, sys.stdout)
        elif args.command == "canary":
            limits = Thresholds(
                args.max_latency_ms,
                args.min_available_gib,
                args.max_swap_used_gib,
                args.max_vllm_swap_mib,
            )
            report = run_canary(
                args.upstream or config.upstream,
                args.model,
                thresholds=limits,
                timeout_s=args.timeout_s,
            )
            return _print_report(report, True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"spark-serve: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
