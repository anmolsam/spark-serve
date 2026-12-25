"""Validated vLLM launch settings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType

from .config import (
    check_int,
    check_keys,
    check_listen,
    check_name,
    check_number,
    check_table,
    check_text,
    load_settings,
)


@dataclass(frozen=True)
class Profile:
    model: str
    served_model_name: str
    parameters_b: float | None = None
    dtype: str = "auto"
    quantization: str = "none"
    kv_cache_dtype: str = "auto"
    num_layers: int = 48
    num_kv_heads: int = 8
    head_dim: int = 128
    max_model_len: int = 32768
    max_num_seqs: int = 4
    max_num_batched_tokens: int = 4096
    gpu_memory_utilization: float = 0.75
    tensor_parallel_size: int = 1
    enable_lora: bool = False
    lora_modules: Mapping[str, str] = field(default_factory=dict)
    max_loras: int = 1
    reasoning_parser: str | None = None
    enable_reasoning: bool = False
    thinking_alias: str | None = None
    nothink_alias: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    docker_image: str = "vllm/vllm-openai:latest"

    def __post_init__(self) -> None:
        check_name("model", self.model)
        check_name("served_model_name", self.served_model_name)
        check_name("docker_image", self.docker_image)
        check_listen(self.host, self.port)
        for key, allowed in (
            ("quantization", ("none", "fp8", "nvfp4")),
            ("dtype", ("auto", "float16", "bfloat16", "float32")),
            ("kv_cache_dtype", ("auto", "fp8")),
        ):
            value: str = getattr(self, key)
            check_text(key, value)
            if value.lower() not in allowed:
                raise ValueError(f"{key} must be one of {', '.join(allowed)}")
            object.__setattr__(self, key, value.lower())
        if self.parameters_b is not None:
            check_number("parameters_b", self.parameters_b)
        check_number("gpu_memory_utilization", self.gpu_memory_utilization, 1)
        for key in (
            "num_layers",
            "num_kv_heads",
            "head_dim",
            "max_model_len",
            "max_num_seqs",
            "max_num_batched_tokens",
            "tensor_parallel_size",
            "max_loras",
        ):
            check_int(key, getattr(self, key))
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("max_num_batched_tokens must be at least max_num_seqs")
        for key in ("enable_lora", "enable_reasoning"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be true or false")
        for key in ("reasoning_parser", "thinking_alias", "nothink_alias"):
            if (name := getattr(self, key)) is not None:
                check_name(key, name)
        if self.enable_reasoning and not self.reasoning_parser:
            raise ValueError("enable_reasoning requires reasoning_parser")
        check_table("lora_modules", self.lora_modules)
        if self.lora_modules and not self.enable_lora:
            raise ValueError("lora_modules requires enable_lora = true")
        names = self.aliases + tuple(self.lora_modules)
        if len(set(names)) != len(names):
            raise ValueError("served model name, aliases and adapter names must be distinct")
        object.__setattr__(self, "lora_modules", MappingProxyType(dict(self.lora_modules)))

    @property
    def aliases(self) -> tuple[str, ...]:
        names = (self.served_model_name, self.thinking_alias, self.nothink_alias)
        return tuple(name for name in names if name is not None)


def load_profile(path: str | Path) -> Profile:
    data = load_settings(Path(path))
    check_keys(data, {item.name for item in fields(Profile)})
    for key in ("model", "served_model_name"):
        if key not in data:
            raise ValueError(f"missing profile setting: {key}")
    return Profile(**data)
