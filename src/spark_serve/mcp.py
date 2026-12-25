"""Read-only JSON-RPC tools over newline-delimited stdio."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .accounting import read_stats
from .health import run_canary
from .profiles import Profile, load_profile
from .render import render_profile
from .routing import ProxyConfig

_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_DESCRIPTIONS = {
    "spark_serve_health": "Check the model list and host memory without generating tokens.",
    "spark_serve_stats": "Read per-caller request, latency and token totals.",
    "spark_serve_render_profile": "Render a listed profile as text without launching it.",
    "spark_serve_list_profiles": "List valid profile filenames in the configured directory.",
}


def _tools() -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for name, description in _DESCRIPTIONS.items():
        schema: dict[str, object] = {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
        if name == "spark_serve_render_profile":
            schema["properties"] = {
                "profile": {
                    "type": "string",
                    "description": "Filename returned by list_profiles",
                },
                "format": {"type": "string", "enum": ["shell", "docker"], "default": "shell"},
            }
            schema["required"] = ["profile"]
        result.append(
            {
                "name": name,
                "description": description,
                "inputSchema": schema,
                "annotations": {"readOnlyHint": True, "destructiveHint": False},
            }
        )
    return result


def _profiles(directory: Path) -> dict[str, Profile]:
    profiles = {}
    for path in sorted(directory.iterdir()):
        if path.suffix not in (".json", ".toml") or path.is_symlink() or not path.is_file():
            continue
        try:
            profiles[path.name] = load_profile(path)
        except (OSError, ValueError, RecursionError):
            continue
    return profiles


def _call(name: str, args: dict[str, Any], config: ProxyConfig, directory: Path) -> str:
    data: object
    if name == "spark_serve_render_profile":
        profile = args.get("profile")
        if not isinstance(profile, str) or args.keys() - {"profile", "format"}:
            raise ValueError("provide a profile filename and optional format")
        profiles = _profiles(directory)
        if profile not in profiles:
            raise ValueError("unknown profile")
        return render_profile(profiles[profile], args.get("format", "shell"))
    if args:
        raise ValueError("this tool takes no arguments")
    if name == "spark_serve_list_profiles":
        data = list(_profiles(directory))
    elif name == "spark_serve_stats":
        data = read_stats(config.database)
    else:
        data = run_canary(
            config.upstream, probe=False, timeout_s=min(15, config.upstream_timeout_s)
        )
    return json.dumps(data)


def _error(identifier: object, code: int, message: str) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": message}}


def handle(
    request: object,
    config: ProxyConfig,
    directory: Path,
) -> dict[str, object] | None:
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return _error(None, -32600, "Invalid Request")
    identifier = request.get("id")
    method = request.get("method")
    if not isinstance(method, str) or type(identifier) not in (int, str, type(None)):
        return _error(None, -32600, "Invalid Request")
    if "id" not in request:
        return None
    params = request.get("params", {})
    if not isinstance(params, dict):
        return _error(identifier, -32602, "Invalid params")

    result: dict[str, object]
    if method == "initialize":
        version = params.get("protocolVersion")
        result = {
            "protocolVersion": version if version in _VERSIONS else _VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "spark-serve", "version": __version__},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": _tools()}
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments", {})
        if not isinstance(name, str) or name not in _DESCRIPTIONS or not isinstance(args, dict):
            return _error(identifier, -32602, "Unknown tool or invalid arguments")
        try:
            text = _call(name, args, config, directory)
        except ValueError as exc:
            return _error(identifier, -32602, str(exc))
        except (OSError, sqlite3.Error):
            result = {
                "isError": True,
                "content": [{"type": "text", "text": "Cannot read local data"}],
            }
        else:
            result = {"isError": False, "content": [{"type": "text", "text": text}]}
    else:
        return _error(identifier, -32601, "Method not found")
    return {"jsonrpc": "2.0", "id": identifier, "result": result}


def serve_stdio(config: ProxyConfig, directory: Path, source: TextIO, sink: TextIO) -> None:
    for line in source:
        response: dict[str, object] | None
        try:
            request = json.loads(line)
        except (ValueError, RecursionError):
            response = _error(None, -32700, "Parse error")
        else:
            response = handle(request, config, directory)
        if response is not None:
            print(json.dumps(response, separators=(",", ":")), file=sink, flush=True)
