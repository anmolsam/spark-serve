"""Configuration shared by the launcher and proxy."""

from __future__ import annotations

import ipaddress
import json
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib


def _portable_toml(source: str) -> dict[str, Any]:
    """Read the flat scalars and one-level tables used in our examples on 3.10."""
    result: dict[str, Any] = {}
    current = result
    for n, raw in enumerate(source.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        table = re.fullmatch(r"\[([\w-]+)\]\s*(?:#.*)?", line)
        if table and table[1] not in result:
            current = {}
            result[table[1]] = current
            continue
        pair = re.fullmatch(
            r"""([\w-]+)\s*=\s*("(?:[^"\\]|\\.)*"|'[^']*'|[^\s#]+)\s*(?:#.*)?""", line
        )
        if not pair or pair[1] in current:
            raise ValueError(f"invalid, duplicate or unsupported TOML at line {n}")
        key, value = pair.groups()
        if value.startswith("'") and value.endswith("'"):
            current[key] = value[1:-1]
        elif value.startswith('"') or value in ("true", "false"):
            current[key] = json.loads(value)
        elif re.fullmatch(r"[+-]?\d(?:_?\d)*(?:\.\d(?:_?\d)*)?(?:[eE][+-]?\d+)?", value):
            current[key] = float(value) if re.search("[.eE]", value) else int(value)
        else:
            raise ValueError(f"unsupported TOML value at line {n}, use JSON or Python 3.11+")
    return result


def load_settings(path: Path) -> dict[str, Any]:
    data: Any
    try:
        source = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            data = json.loads(source)
        elif sys.version_info >= (3, 11):
            data = tomllib.loads(source)
        else:
            data = _portable_toml(source)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain an object")
    return data


def check_keys(data: Mapping[str, object], allowed: set[str]) -> None:
    unknown = data.keys() - allowed
    if unknown:
        raise ValueError("unknown setting(s): " + ", ".join(sorted(unknown)))


def check_text(key: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{key} must be a non-empty printable string")


def check_name(key: str, value: str) -> None:
    check_text(key, value)
    if value.startswith("-") or "=" in value or any(c.isspace() for c in value):
        raise ValueError(f"{key} cannot start with '-' or contain whitespace or '='")


def check_int(key: str, value: int, minimum: int = 1, maximum: int = 2**31 - 1) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer in [{minimum}, {maximum}]")


def check_number(key: str, value: float, maximum: float = 1e9, *, zero: bool = False) -> None:
    if (
        type(value) not in (int, float)
        or not 0 <= value <= maximum
        or not math.isfinite(value)
        or (value == 0 and not zero)
    ):
        lower = "[0" if zero else "(0"
        raise ValueError(f"{key} must be a number in {lower}, {maximum}]")


def check_listen(host: str, port: int, *, ephemeral: bool = False) -> None:
    check_text("host", host)
    if host != "localhost":
        try:
            ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError("host must be localhost or an IP address") from exc
    check_int("port", port, 0 if ephemeral else 1, 65535)


def check_table(key: str, table: Mapping[str, str]) -> None:
    if not isinstance(table, Mapping):
        raise ValueError(f"{key} must be a table")
    for name, value in table.items():
        check_name(f"{key} name", name)
        check_text(f"{key}.{name}", value)
