from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from spark_serve.config import _portable_toml, load_settings
from spark_serve.profiles import Profile, load_profile
from spark_serve.render import render_docker, render_profile, render_shell, server_args
from spark_serve.routing import load_config
from spark_serve.scheduler import Priority

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "src" / "spark_serve" / "profile.toml"
CONFIG = PROFILE.with_name("config.toml")


def test_example_render() -> None:
    profile = load_profile(PROFILE)
    text = render_profile(profile)
    assert text == render_shell(load_profile(PROFILE))
    assert text.startswith("#!/bin/sh\nset -eu\n")
    args = shlex.split(text.splitlines()[2])
    assert args[:4] == ["exec", "vllm", "serve", "example/reasoning-35b"]
    assert args[4:8] == ["--served-model-name", "model", "model-thinking", "model-nothink"]
    expected = {
        "--host": "127.0.0.1",
        "--port": "8000",
        "--max-model-len": "32768",
        "--max-num-batched-tokens": "4096",
        "--max-num-seqs": "4",
        "--tensor-parallel-size": "1",
        "--gpu-memory-utilization": "0.75",
        "--quantization": "fp8",
        "--dtype": "bfloat16",
    }
    for flag, value in expected.items():
        assert args[args.index(flag) + 1] == value
    assert "--enable-lora" not in args


def test_docker_port_and_no_quantization() -> None:
    profile = load_profile(ROOT / "examples" / "fast.toml")
    args = shlex.split(render_profile(profile, "docker"))
    assert args[:6] == ["docker", "run", "--rm", "--gpus", "all", "--ipc=host"]
    assert args[args.index("-p") + 1] == "127.0.0.1:8000:8000"
    assert args[args.index("--host") + 1] == "0.0.0.0"
    assert args[args.index("serve") + 1] == "example/fast-3b"
    assert "--quantization" not in args
    assert "--enable-lora" in args
    assert args[args.index("--max-loras") + 1] == "2"
    assert args[-2:] == ["editor=example/editor-adapter", "reviewer=example/reviewer-adapter"]
    assert render_docker(profile) == render_profile(profile, "docker")


def test_flags_quoting_and_deterministic_adapter_order(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(
        json.dumps(
            {
                "model": "example/reasoning-35b",
                "served_model_name": "model",
                "quantization": "NVFP4",
                "kv_cache_dtype": "FP8",
                "tensor_parallel_size": 2,
                "host": "::1",
                "port": 7777,
                "enable_reasoning": True,
                "reasoning_parser": "example_parser",
                "enable_lora": True,
                "lora_modules": {"z": "relative/with space;$value", "a": "example/alpha"},
                "docker_image": "example/engine:1",
            }
        )
    )
    profile = load_profile(path)
    args = server_args(profile)
    assert args[args.index("--quantization") + 1] == "modelopt_fp4"
    assert args[args.index("--kv-cache-dtype") + 1] == "fp8"
    assert args[args.index("--tensor-parallel-size") + 1] == "2"
    assert args[-3:] == ["--enable-reasoning", "--reasoning-parser", "example_parser"]
    assert args[args.index("--lora-modules") + 1 :][:2] == [
        "a=example/alpha",
        "z=relative/with space;$value",
    ]
    shell = render_shell(profile)
    assert shlex.split(shell.splitlines()[-1])[4:] == args
    docker = shlex.split(render_docker(profile))
    assert "[::1]:7777:7777" in docker
    assert "example/engine:1" in docker
    with pytest.raises(ValueError, match="format"):
        render_profile(profile, "bad")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("port", 0),
        ("port", 65536),
        ("max_num_seqs", True),
        ("max_num_seqs", 0),
        ("max_model_len", -1),
        ("max_num_batched_tokens", 3),
        ("enable_lora", "true"),
        ("gpu_memory_utilization", 1.1),
        ("gpu_memory_utilization", 0),
        ("gpu_memory_utilization", float("nan")),
        ("num_layers", -1),
        ("head_dim", 0),
        ("num_kv_heads", "8"),
        ("parameters_b", 0),
        ("quantization", "int4"),
        ("quantization", 8),
        ("tensor_parallel_size", 0),
        ("dtype", "unsupported"),
        ("kv_cache_dtype", "unsupported"),
        ("host", "bad host"),
        ("model", "--not-a-model"),
        ("served_model_name", ""),
        ("lora_modules", {"editor": "example/adapter"}),
        ("lora_modules", "adapter"),
        ("max_loras", 0),
        ("reasoning_parser", "bad\nparser"),
        ("enable_reasoning", True),
        ("unknown", 4),
        ("docker_image", "--option"),
    ],
)
def test_invalid_profile_reports_setting(tmp_path: Path, key: str, value: object) -> None:
    path = tmp_path / "p.json"
    data: dict[str, object] = {"model": "example/fast-3b", "served_model_name": "model"}
    data[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=key):
        load_profile(path)


def test_collision_and_missing_fields(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="distinct"):
        Profile("example/fast-3b", "model", thinking_alias="model")
    with pytest.raises(ValueError, match="distinct"):
        Profile("example/fast-3b", "model", enable_lora=True, lora_modules={"model": "adapter"})
    path = tmp_path / "p.toml"
    path.write_text('model = "example/fast-3b"\n')
    with pytest.raises(ValueError, match="served_model_name"):
        load_profile(path)
    path.write_text("bad input")
    with pytest.raises(ValueError, match="p.toml"):
        load_profile(path)


def test_config_paths_are_relative_to_config(tmp_path: Path) -> None:
    (tmp_path / "profile.toml").write_bytes(PROFILE.read_bytes())
    path = tmp_path / "config.toml"
    path.write_bytes(CONFIG.read_bytes())
    config = load_config(path)
    assert config.profile == load_profile(PROFILE)
    assert config.database == tmp_path / "usage.sqlite"
    assert config.priority("console") == Priority.INTERACTIVE
    assert config.priority("missing") == Priority.BATCH


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("upstream", "file:///tmp", "upstream"),
        ("upstream", "http://127.0.0.1?query", "upstream"),
        ("max_in_flight", 0, "max_in_flight"),
        ("max_queue", -1, "max_queue"),
        ("aging_s", 0, "aging_s"),
        ("queue_timeout_s", False, "queue_timeout_s"),
        ("upstream_timeout_s", -1, "upstream_timeout_s"),
        ("callers", {"worker": "urgent"}, "priority"),
        ("callers", {"bad name": "batch"}, "callers"),
        ("default_priority", "urgent", "priority"),
        ("compaction_max_tokens", -1, "compaction_max_tokens"),
        ("database", 3, "database"),
        ("profile", False, "profile"),
        ("extra", "value", "extra"),
    ],
)
def test_invalid_config(tmp_path: Path, key: str, value: object, match: str) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({key: value}))
    with pytest.raises(ValueError, match=match):
        load_config(path)


def test_portable_reader_handles_shipped_toml() -> None:
    for source in (PROFILE, CONFIG, ROOT / "examples" / "fast.toml"):
        assert _portable_toml(source.read_text()) == load_settings(source)
    assert _portable_toml("n = 1_000 # count\n[label]\nx = 'a # b'\n") == {
        "n": 1000,
        "label": {"x": "a # b"},
    }
    for invalid in ("a=1\na=2", "[table]\n[table]", "x = [1,2]", "x = true garbage"):
        with pytest.raises(ValueError):
            _portable_toml(invalid)
