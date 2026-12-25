"""Deterministic, shell-quoted commands. Rendering never launches a process."""

from __future__ import annotations

import shlex

from .profiles import Profile


def server_args(profile: Profile, *, container: bool = False) -> list[str]:
    args = [
        "--served-model-name",
        *profile.aliases,
        "--host",
        "0.0.0.0" if container else profile.host,
        "--port",
        str(profile.port),
        "--dtype",
        profile.dtype,
        "--max-model-len",
        str(profile.max_model_len),
        "--max-num-seqs",
        str(profile.max_num_seqs),
        "--max-num-batched-tokens",
        str(profile.max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(profile.gpu_memory_utilization),
        "--tensor-parallel-size",
        str(profile.tensor_parallel_size),
    ]
    if profile.quantization != "none":
        backend = "modelopt_fp4" if profile.quantization == "nvfp4" else "fp8"
        args.extend(["--quantization", backend])
    if profile.kv_cache_dtype != "auto":
        args.extend(["--kv-cache-dtype", profile.kv_cache_dtype])
    if profile.enable_lora:
        args.extend(["--enable-lora", "--max-loras", str(profile.max_loras)])
        if profile.lora_modules:
            args.append("--lora-modules")
            args.extend(f"{key}={value}" for key, value in sorted(profile.lora_modules.items()))
    if profile.enable_reasoning:
        args.append("--enable-reasoning")
    if profile.reasoning_parser:
        args.extend(["--reasoning-parser", profile.reasoning_parser])
    return args


def render_shell(profile: Profile) -> str:
    command = shlex.join(["vllm", "serve", profile.model, *server_args(profile)])
    return f"#!/bin/sh\nset -eu\nexec {command}\n"


def render_docker(profile: Profile) -> str:
    host = "127.0.0.1" if profile.host == "localhost" else profile.host
    if ":" in host:
        host = f"[{host}]"
    command = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "-p",
        f"{host}:{profile.port}:{profile.port}",
        "--entrypoint",
        "vllm",
        profile.docker_image,
        "serve",
        profile.model,
        *server_args(profile, container=True),
    ]
    return shlex.join(command) + "\n"


def render_profile(profile: Profile, format: str = "shell") -> str:
    if format == "docker":
        return render_docker(profile)
    if format == "shell":
        return render_shell(profile)
    raise ValueError("format must be shell or docker")
