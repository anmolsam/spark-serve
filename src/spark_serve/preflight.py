"""Check launch feasibility without starting the engine or changing the host."""

from __future__ import annotations

import shutil
import socket
from collections.abc import Callable
from pathlib import Path

from .checks import Check, Report, check, report
from .memory import GIB, MemorySnapshot, estimate_memory, read_memory
from .profiles import Profile


def free_disk(path: Path) -> int:
    while not path.exists() and path != path.parent:
        path = path.parent
    if not path.is_dir():
        raise ValueError("cache path is not a directory")
    return shutil.disk_usage(path).free


def port_available(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def run_preflight(
    profile: Profile,
    cache_dir: Path,
    *,
    memory_reader: Callable[[], MemorySnapshot] = read_memory,
    disk_reader: Callable[[Path], int] = free_disk,
    port_reader: Callable[[str, int], bool] = port_available,
) -> Report:
    checks: dict[str, Check] = {}
    estimate = estimate_memory(profile)
    try:
        memory = memory_reader()
    except (OSError, ValueError) as exc:
        checks["ram"] = check("warn", f"RAM unknown: {exc}")
        checks["swap"] = check("warn", "swap counters unavailable")
        checks["footprint"] = check(
            "warn",
            "cannot compare with available RAM",
            weights_bytes=estimate.weights_bytes,
            kv_bytes=estimate.kv_bytes,
        )
    else:
        available = memory.available_bytes
        reserve = max(2 * GIB, memory.total_bytes // 10)
        budget = int(memory.total_bytes * profile.gpu_memory_utilization)
        checks["ram"] = check(
            "warn" if available < reserve or budget > available else "pass",
            f"{available / GIB:.2f} GiB available, {budget / GIB:.2f} GiB configured budget",
            available_bytes=available,
            total_bytes=memory.total_bytes,
            low_bytes=reserve,
            budget_bytes=budget,
        )
        checks["swap"] = check(
            "warn" if memory.swap_used_bytes else "pass",
            f"{memory.swap_used_bytes / GIB:.2f} GiB swap in use",
            used_bytes=memory.swap_used_bytes,
            total_bytes=memory.swap_total_bytes,
            threshold_bytes=0,
        )
        limit = min(available, budget)
        total = estimate.total_bytes
        if total is None and estimate.kv_bytes >= limit:
            state = "fail"
            message = f"full KV alone needs {estimate.kv_bytes / GIB:.2f} GiB, limit {limit / GIB:.2f} GiB"
        elif total is None:
            state = "warn"
            message = "set parameters_b to include weights in the estimate"
        else:
            state = "fail" if total > limit else "warn" if total > 0.9 * limit else "pass"
            message = f"weights + full KV {total / GIB:.2f} GiB, limit {limit / GIB:.2f} GiB"
        checks["footprint"] = check(
            state,
            message,
            weights_bytes=estimate.weights_bytes,
            kv_bytes=estimate.kv_bytes,
            total_bytes=total,
            limit_bytes=limit,
            warn_bytes=int(limit * 0.9),
        )

    try:
        free = disk_reader(cache_dir)
    except (OSError, ValueError) as exc:
        checks["disk"] = check("warn", f"cache space unknown: {exc}")
    else:
        required = estimate.weights_bytes
        status = "warn" if required is None else "fail" if free < required else "pass"
        checks["disk"] = check(
            status,
            f"{free / GIB:.2f} GiB free for the model cache",
            free_bytes=free,
            required_bytes=required,
        )
    available_port = port_reader(profile.host, profile.port)
    checks["port"] = check(
        "pass" if available_port else "fail",
        f"{profile.host}:{profile.port} " + ("available" if available_port else "cannot bind"),
        host=profile.host,
        port=profile.port,
    )
    return report(checks, "pass")
