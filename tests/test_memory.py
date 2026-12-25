from __future__ import annotations

import socket
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from spark_serve import memory
from spark_serve.memory import (
    GIB,
    MIB,
    MemorySnapshot,
    estimate_memory,
    parse_meminfo,
    parse_swapusage,
    parse_vm_stat,
    read_memory,
    read_vllm_swap,
)
from spark_serve.preflight import free_disk, port_available, run_preflight
from spark_serve.profiles import Profile

from .support import HEALTHY

VM = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               123.
Pages active:                           48000.
Pages inactive:                           100.
Pages speculative:                         10.
"""
SWAP = "vm.swapusage: total = 2.00G  used = 1.25M  free = 2046.75M"
MODEL = Profile("example/reasoning-35b", "model", parameters_b=35, quantization="fp8")


def test_linux_memory_counters() -> None:
    source = """MemTotal:      2000 kB
MemAvailable:   800 kB
MemFree:        100 kB
Buffers:        200 kB
Cached:         300 kB
SwapTotal:     1000 kB
SwapFree:       900 kB
HugePages_Total: 0
"""
    assert parse_meminfo(source) == MemorySnapshot(
        2000 * 1024, 800 * 1024, 1000 * 1024, 100 * 1024
    )
    older = source.replace("MemAvailable:   800 kB\n", "")
    assert parse_meminfo(older).available_bytes == 600 * 1024
    with pytest.raises(ValueError, match="MemTotal"):
        parse_meminfo("MemFree: 1 kB")


def test_mac_counters_and_best_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_vm_stat(VM) == 233 * 16384
    assert parse_swapusage(SWAP) == (2 * GIB, 5 * MIB // 4)

    def command(*args: str) -> str:
        return {"hw.memsize": str(128 * GIB), "vm_stat": VM, "vm.swapusage": SWAP}[args[-1]]

    monkeypatch.setattr(memory, "_command", command)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert read_memory() == MemorySnapshot(128 * GIB, 233 * 16384, 2 * GIB, 5 * MIB // 4)
    assert read_vllm_swap() is None
    with pytest.raises(ValueError):
        parse_vm_stat("")
    with pytest.raises(ValueError):
        parse_swapusage("total = 0")
    monkeypatch.setattr(sys, "platform", "unsupported")
    with pytest.raises(OSError):
        read_memory()


def test_vllm_swap_only_counts_engine_processes(tmp_path: Path) -> None:
    for pid, cmdline, swap in [
        ("1", b"python\0-m\0vllm.entrypoints.api_server", 123),
        ("2", b"EngineCore\0", 0),
        ("3", b"VLLM::EngineCore", 512),
        ("4", b"python\0other.py", 5555),
        ("5", b"vllm\0serve", None),
        ("self", b"vllm", 5000),
    ]:
        folder = tmp_path / pid
        folder.mkdir()
        (folder / "cmdline").write_bytes(cmdline)
        if swap is not None:
            (folder / "status").write_text(f"VmRSS:\t 2048 kB\nVmSwap:\t{swap} kB\n")
    (tmp_path / "6").mkdir()
    assert read_vllm_swap(tmp_path) == {1: 123 * 1024, 2: 0, 3: 512 * 1024}


@pytest.mark.parametrize(
    ("quantization", "dtype", "weight_bytes", "kv_bytes"),
    [
        ("none", "auto", 2, 2),
        ("none", "float32", 4, 4),
        ("fp8", "bfloat16", 1, 2),
        ("nvfp4", "float16", 0.5, 2),
    ],
)
def test_weight_and_kv_math(
    quantization: str, dtype: str, weight_bytes: float, kv_bytes: int
) -> None:
    profile = replace(MODEL, quantization=quantization, dtype=dtype)
    result = estimate_memory(profile)
    assert result.weights_bytes == 35 * 10**9 * weight_bytes
    assert result.kv_bytes == 2 * 48 * 8 * 128 * 32768 * 4 * kv_bytes
    assert result.total_bytes == result.weights_bytes + result.kv_bytes
    tuned = replace(profile, kv_cache_dtype="fp8", max_num_seqs=2)
    assert estimate_memory(tuned).kv_bytes == result.kv_bytes // (kv_bytes * 2)


def test_preflight_pass_and_pressure(tmp_path: Path) -> None:
    result = run_preflight(
        MODEL,
        tmp_path,
        memory_reader=lambda: HEALTHY,
        disk_reader=lambda path: 50 * GIB,
        port_reader=lambda host, port: True,
    )
    assert result["status"] == "pass"
    assert set(result["checks"]) == {"ram", "swap", "disk", "port", "footprint"}
    pressure = replace(HEALTHY, available_bytes=4 * GIB, swap_used_bytes=GIB)
    result = run_preflight(
        MODEL,
        tmp_path,
        memory_reader=lambda: pressure,
        disk_reader=lambda path: 5 * GIB,
        port_reader=lambda host, port: False,
    )
    assert result["status"] == "fail"
    checks = result["checks"]
    assert checks["ram"]["status"] == checks["swap"]["status"] == "warn"
    assert (
        checks["footprint"]["status"]
        == checks["disk"]["status"]
        == checks["port"]["status"]
        == "fail"
    )
    assert checks["footprint"]["details"]["limit_bytes"] == 4 * GIB


def test_preflight_budget_warning_and_unknown_size(tmp_path: Path) -> None:
    def status(profile: Profile) -> str:
        result = run_preflight(
            profile,
            tmp_path,
            memory_reader=lambda: HEALTHY,
            disk_reader=lambda path: 100 * GIB,
            port_reader=lambda host, port: True,
        )
        return result["checks"]["footprint"]["status"]

    assert status(replace(MODEL, gpu_memory_utilization=0.1)) == "fail"
    assert status(replace(MODEL, gpu_memory_utilization=0.46)) == "warn"
    assert status(replace(MODEL, parameters_b=None)) == "warn"
    assert estimate_memory(replace(MODEL, parameters_b=None)).total_bytes is None


def test_missing_counters_and_disk_are_reported(tmp_path: Path) -> None:
    def unavailable(*args: object) -> int:
        raise OSError("no counters")

    def unavailable_memory() -> MemorySnapshot:
        raise ValueError("no counters")

    result = run_preflight(
        MODEL,
        tmp_path,
        memory_reader=unavailable_memory,
        disk_reader=unavailable,
        port_reader=lambda host, port: True,
    )
    assert result["status"] == "warn"
    assert result["checks"]["disk"]["status"] == "warn"
    assert result["checks"]["ram"]["status"] == "warn"
    assert free_disk(tmp_path / "not-created" / "cache") > 0
    assert not (tmp_path / "not-created").exists()
    file = tmp_path / "regular"
    file.touch()
    with pytest.raises(ValueError):
        free_disk(file)


def test_swap_canary_does_not_count_itself_or_other_tools(tmp_path: Path) -> None:
    commands = [
        b"python\0-m\0spark_serve\0canary\0--max-vllm-swap-mib\00",
        b"reader\0logs/vllm.log",
        b"python3\0bin/vllm\0serve\0example/fast-3b",
        b"VLLM::Worker_TP0\0",
        b"python3\0-u\0-m\0vllm.entrypoints.api_server\0",
        b"bin/vllm\0serve\0example/fast-3b",
    ]
    for pid, cmdline in enumerate(commands, start=1):
        folder = tmp_path / str(pid)
        folder.mkdir()
        (folder / "cmdline").write_bytes(cmdline)
        (folder / "status").write_text("VmSwap: 123 kB\n")
    assert read_vllm_swap(tmp_path) == {pid: 123 * 1024 for pid in (3, 4, 5, 6)}


def test_cache_alone_can_exceed_budget(tmp_path: Path) -> None:
    profile = replace(MODEL, parameters_b=None, max_model_len=262144)
    result = run_preflight(
        profile,
        tmp_path,
        memory_reader=lambda: HEALTHY,
        disk_reader=lambda path: 100 * GIB,
        port_reader=lambda host, port: True,
    )
    assert result["checks"]["footprint"]["status"] == "fail"


def test_port_probe_releases_its_socket() -> None:
    host = "127.0.0.1"
    with socket.socket() as listener:
        try:
            listener.bind((host, 0))
        except PermissionError:
            assert not port_available(host, 0)
            return
        listener.listen()
        port = listener.getsockname()[1]
        assert not port_available(host, port)
    assert port_available(host, port)
    assert port_available(host, port)
