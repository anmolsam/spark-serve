"""Small HTTP probes and local memory pressure signals."""

from __future__ import annotations

import http.client
import time
from collections.abc import Callable
from dataclasses import dataclass

from .checks import Check, Report, check, report
from .config import check_number
from .memory import GIB, MIB, MemorySnapshot, read_memory, read_vllm_swap
from .transport import Upstream


@dataclass(frozen=True)
class Thresholds:
    max_latency_ms: float = 5000
    min_available_gib: float = 8
    max_swap_used_gib: float = 1
    max_vllm_swap_mib: float = 0

    def __post_init__(self) -> None:
        for key, value in vars(self).items():
            check_number(key, value, zero=True)


def _host_checks(
    limits: Thresholds,
    memory_reader: Callable[[], MemorySnapshot],
    swap_reader: Callable[[], dict[int, int] | None],
) -> dict[str, Check]:
    checks: dict[str, Check] = {}
    try:
        memory = memory_reader()
    except (OSError, ValueError) as exc:
        checks["ram"] = check("warn", f"host counters unavailable: {exc}")
        checks["swap"] = check("warn", "host swap unknown")
    else:
        low = memory.available_bytes < limits.min_available_gib * GIB
        high = memory.swap_used_bytes > limits.max_swap_used_gib * GIB
        checks["ram"] = check(
            "warn" if low else "ok",
            "low available RAM" if low else "RAM within limits",
            available_bytes=memory.available_bytes,
            total_bytes=memory.total_bytes,
        )
        checks["swap"] = check(
            "warn" if high else "ok",
            "high swap usage" if high else "swap within limits",
            used_bytes=memory.swap_used_bytes,
            total_bytes=memory.swap_total_bytes,
        )
    try:
        pages = swap_reader()
    except (OSError, ValueError) as exc:
        checks["vllm_swap"] = check("warn", f"engine swap unknown: {exc}")
    else:
        if pages is None:
            checks["vllm_swap"] = check("warn", "process swap unsupported", supported=False)
        elif not pages:
            checks["vllm_swap"] = check("warn", "no visible engine processes", supported=True)
        else:
            total = sum(pages.values())
            over = total > limits.max_vllm_swap_mib * MIB
            checks["vllm_swap"] = check(
                "fail" if over else "ok",
                "engine swap exceeds limit" if over else "engine swap within limits",
                supported=True,
                used_bytes=total,
                by_pid_bytes=pages,
            )
    checks["ram"]["details"]["min_available_gib"] = limits.min_available_gib
    checks["swap"]["details"]["max_swap_used_gib"] = limits.max_swap_used_gib
    checks["vllm_swap"]["details"]["max_vllm_swap_mib"] = limits.max_vllm_swap_mib
    return checks


def run_canary(
    upstream: str,
    model: str | None = None,
    *,
    thresholds: Thresholds = Thresholds(),
    timeout_s: float = 15,
    probe: bool = True,
    memory_reader: Callable[[], MemorySnapshot] = read_memory,
    swap_reader: Callable[[], dict[int, int] | None] = read_vllm_swap,
    clock: Callable[[], float] = time.monotonic,
) -> Report:
    check_number("timeout_s", timeout_s)
    client = Upstream(upstream, timeout_s)
    checks = _host_checks(thresholds, memory_reader, swap_reader)
    try:
        data = client.json("/v1/models").get("data")
        if not isinstance(data, list):
            raise ValueError("missing model list")
        models = [
            item["id"]
            for item in data
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
        ]
        if not models:
            raise ValueError("empty model list")
        if model is None:
            model = models[0]
        if model not in models:
            raise ValueError("requested model is not advertised")
        checks["models"] = check(
            "ok", "models available", count=len(models), model=model, timeout_s=timeout_s
        )
    except (OSError, ValueError, http.client.HTTPException, RecursionError) as exc:
        checks["models"] = check("fail", f"model check failed: {exc}", timeout_s=timeout_s)
        if probe:
            checks["latency"] = check(
                "warn",
                "probe skipped after model check failure",
                max_latency_ms=thresholds.max_latency_ms,
                timeout_s=timeout_s,
            )
        return report(checks, "ok")

    if probe:
        start = clock()
        try:
            completion = client.json(
                "/v1/chat/completions",
                {
                    "model": model,
                    "max_tokens": 1,
                    "stream": False,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            choices = completion.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError("missing completion choices")
        except (OSError, ValueError, http.client.HTTPException, RecursionError) as exc:
            checks["latency"] = check("fail", f"completion failed: {exc}")
        else:
            elapsed = (clock() - start) * 1000
            slow = elapsed > thresholds.max_latency_ms
            checks["latency"] = check(
                "warn" if slow else "ok",
                "slow completion" if slow else "completion within limit",
                latency_ms=round(elapsed, 3),
            )
        checks["latency"]["details"]["max_latency_ms"] = thresholds.max_latency_ms
        checks["latency"]["details"]["timeout_s"] = timeout_s
    return report(checks, "ok")
