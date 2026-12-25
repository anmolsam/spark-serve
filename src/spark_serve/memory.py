"""Host counters and an independent, conservative estimate of model residency."""

from __future__ import annotations

import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .profiles import Profile

MIB = 1024**2
GIB = 1024**3


@dataclass(frozen=True)
class MemorySnapshot:
    total_bytes: int
    available_bytes: int
    swap_total_bytes: int
    swap_used_bytes: int

    def __post_init__(self) -> None:
        if self.total_bytes <= 0 or not 0 <= self.available_bytes <= self.total_bytes:
            raise ValueError("invalid available RAM reading")
        if not 0 <= self.swap_used_bytes <= self.swap_total_bytes:
            raise ValueError("invalid swap reading")


@dataclass(frozen=True)
class MemoryEstimate:
    weights_bytes: int | None
    kv_bytes: int

    @property
    def total_bytes(self) -> int | None:
        return None if self.weights_bytes is None else self.weights_bytes + self.kv_bytes


def estimate_memory(profile: Profile) -> MemoryEstimate:
    dtype_bytes = 4 if profile.dtype == "float32" else 2
    weight_bytes = {"none": dtype_bytes, "fp8": 1, "nvfp4": 0.5}[profile.quantization]
    weights = None
    if profile.parameters_b is not None:
        weights = math.ceil(profile.parameters_b * 1_000_000_000 * weight_bytes)
    cache_bytes = 1 if profile.kv_cache_dtype == "fp8" else dtype_bytes
    kv = (
        2
        * profile.num_layers
        * profile.num_kv_heads
        * profile.head_dim
        * cache_bytes
        * profile.max_model_len
        * profile.max_num_seqs
    )
    return MemoryEstimate(weights, kv)


def _kib_fields(source: str) -> dict[str, int]:
    return {
        key: int(value) * 1024
        for key, value in re.findall(r"^(\w+):[ \t]+(\d+)[ \t]+kB\b", source, re.M)
    }


def parse_meminfo(source: str) -> MemorySnapshot:
    values = _kib_fields(source)
    try:
        total = values["MemTotal"]
        available = values.get("MemAvailable")
        if available is None:
            available = values["MemFree"] + values["Buffers"] + values["Cached"]
        swap = values["SwapTotal"]
        return MemorySnapshot(total, available, swap, swap - values["SwapFree"])
    except KeyError as exc:
        raise ValueError(f"missing memory counter {exc.args[0]}") from exc


def parse_vm_stat(source: str) -> int:
    match = re.search(r"page size of (\d+) bytes", source)
    pages = dict(re.findall(r"^Pages ([a-z ]+):\s*(\d+)", source, re.M))
    if not match or "free" not in pages:
        raise ValueError("missing page size or free pages in vm_stat")
    # Reclaimable pages are an approximation, especially under compression.
    return int(match[1]) * sum(
        int(pages.get(key, "0")) for key in ("free", "inactive", "speculative")
    )


def parse_swapusage(source: str) -> tuple[int, int]:
    units = {"": 1, "K": 1024, "M": MIB, "G": GIB, "T": 1024 * GIB}
    values = {
        name: round(float(value) * units[unit])
        for name, value, unit in re.findall(
            r"\b(total|used)\s*=\s*(\d+(?:\.\d+)?)([KMGT]?)B?\b", source
        )
    }
    if "total" not in values or "used" not in values:
        raise ValueError("missing swap counters in vm.swapusage")
    return values["total"], values["used"]


def _command(*args: str) -> str:
    try:
        return subprocess.check_output(args, text=True, timeout=3, stderr=subprocess.DEVNULL)
    except subprocess.SubprocessError as exc:
        raise OSError(f"{args[0]} failed") from exc


def read_memory() -> MemorySnapshot:
    if sys.platform.startswith("linux"):
        return parse_meminfo(Path("/proc/meminfo").read_text(encoding="ascii"))
    if sys.platform == "darwin":
        total = int(_command("sysctl", "-n", "hw.memsize"))
        available = parse_vm_stat(_command("vm_stat"))
        swap, used = parse_swapusage(_command("sysctl", "-n", "vm.swapusage"))
        return MemorySnapshot(total, min(total, available), swap, used)
    raise OSError("host memory counters unavailable on this platform")


def _engine_command(cmdline: bytes) -> bool:
    # Restrict matches to a process title, executable, script or Python module.
    # Other tools can mention the engine in paths or command-line options.
    args = cmdline.lower().replace(b"\0", b" ").split()
    if not args:
        return False
    executable = args[0].rsplit(b"/", 1)[-1]
    if executable.startswith(b"python"):
        for arg in args[1:]:
            if arg == b"-c":
                return False
            if not arg.startswith(b"-"):
                executable = arg.rsplit(b"/", 1)[-1]
                break
    return executable == b"vllm" or executable.startswith((b"vllm::", b"vllm.", b"enginecore"))


def read_vllm_swap(proc: Path | None = None) -> dict[int, int] | None:
    """Return VmSwap bytes per visible engine process, or None if unsupported."""
    if proc is None:
        if not sys.platform.startswith("linux"):
            return None
        proc = Path("/proc")
    result: dict[int, int] = {}
    for directory in proc.iterdir():
        if not directory.name.isdecimal():
            continue
        try:
            command = (directory / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if not _engine_command(command):
            continue
        try:
            fields = _kib_fields(
                (directory / "status").read_text(encoding="ascii", errors="replace")
            )
        except (FileNotFoundError, ProcessLookupError):
            continue
        if "VmSwap" in fields:
            result[int(directory.name)] = fields["VmSwap"]
    return result
