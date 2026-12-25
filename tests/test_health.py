from __future__ import annotations

from dataclasses import replace

import pytest

from spark_serve.health import Thresholds, run_canary
from spark_serve.memory import GIB, MIB, MemorySnapshot

from .support import CHAT, HEALTHY, MockUpstream


def test_tiny_completion_and_health(upstream: MockUpstream) -> None:
    clock = iter([10.0, 10.125])
    result = run_canary(
        upstream.url,
        memory_reader=lambda: HEALTHY,
        swap_reader=lambda: {10: 0},
        clock=lambda: next(clock),
    )
    assert result["status"] == "ok"
    assert result["checks"]["latency"]["details"]["latency_ms"] == 125
    get, post = upstream.state.seen
    assert get.path == "/v1/models"
    assert post.path == CHAT
    assert post.payload["model"] == "model"
    assert post.payload["max_tokens"] == 1
    assert post.payload["stream"] is False
    assert len(post.payload["messages"]) == 1


def test_slow_probe_and_low_ram_warn(upstream: MockUpstream) -> None:
    clock = iter([0.0, 1.0])
    pressure = replace(HEALTHY, available_bytes=3 * GIB, swap_used_bytes=2 * GIB)
    result = run_canary(
        upstream.url.removesuffix("/v1"),
        "model-nothink",
        thresholds=Thresholds(max_latency_ms=999),
        memory_reader=lambda: pressure,
        swap_reader=lambda: {50: 0},
        clock=lambda: next(clock),
    )
    assert result["status"] == "warn"
    for name in ("latency", "ram", "swap"):
        assert result["checks"][name]["status"] == "warn"
    assert upstream.state.seen[1].payload["model"] == "model-nothink"


@pytest.mark.parametrize(("swap_mib", "status"), [(0, "ok"), (2, "ok"), (3, "fail")])
def test_engine_swap_threshold(upstream: MockUpstream, swap_mib: int, status: str) -> None:
    result = run_canary(
        upstream.url,
        thresholds=Thresholds(max_vllm_swap_mib=2),
        memory_reader=lambda: HEALTHY,
        swap_reader=lambda: {5: swap_mib * MIB, 6: 0},
        probe=False,
    )
    assert result["status"] == status
    assert result["checks"]["vllm_swap"]["details"]["used_bytes"] == swap_mib * MIB
    assert "latency" not in result["checks"]
    assert len(upstream.state.seen) == 1


def test_unsupported_and_missing_readings(upstream: MockUpstream) -> None:
    def missing() -> MemorySnapshot:
        raise OSError("missing readings")

    report = run_canary(upstream.url, memory_reader=missing, swap_reader=lambda: None)
    assert report["status"] == "warn"
    assert report["checks"]["ram"]["status"] == "warn"
    assert report["checks"]["vllm_swap"]["details"]["supported"] is False
    report = run_canary(upstream.url, memory_reader=lambda: HEALTHY, swap_reader=lambda: {})
    assert report["checks"]["vllm_swap"]["status"] == "warn"


@pytest.mark.parametrize(
    ("model_status", "names", "complete_status", "check"),
    [
        (503, ["model"], 200, "models"),
        (200, [], 200, "models"),
        (200, ["other"], 200, "models"),
        (200, ["model"], 500, "latency"),
    ],
)
def test_failed_probes(
    upstream: MockUpstream,
    model_status: int,
    names: list[str],
    complete_status: int,
    check: str,
) -> None:
    upstream.state.model_status = model_status
    upstream.state.models = names
    upstream.state.complete_status = complete_status
    report = run_canary(
        upstream.url, "model", memory_reader=lambda: HEALTHY, swap_reader=lambda: {1: 0}
    )
    assert report["status"] == report["checks"][check]["status"] == "fail"
    assert len(upstream.state.seen) == (1 if check == "models" else 2)


def test_invalid_limits() -> None:
    with pytest.raises(ValueError, match="max_latency_ms"):
        Thresholds(max_latency_ms=-1)


def test_failures_keep_thresholds_and_reject_truncated_models(upstream: MockUpstream) -> None:
    def unavailable() -> MemorySnapshot:
        raise OSError("unavailable")

    upstream.state.truncate_models = True
    result = run_canary(
        upstream.url,
        memory_reader=unavailable,
        swap_reader=lambda: None,
        thresholds=Thresholds(40, 3, 2, 1),
        timeout_s=7,
    )
    assert result["status"] == "fail"
    checks = result["checks"]
    assert checks["models"]["details"]["timeout_s"] == 7
    assert checks["latency"]["details"]["max_latency_ms"] == 40
    assert checks["swap"]["details"]["max_swap_used_gib"] == 2
    assert checks["ram"]["details"]["min_available_gib"] == 3
    assert checks["vllm_swap"]["details"]["max_vllm_swap_mib"] == 1
