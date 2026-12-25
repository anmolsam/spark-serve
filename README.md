# spark-serve

Launch a local vLLM model, give interactive requests priority over background work, and spot memory pressure before it stalls inference. spark-serve runs on Python 3.10+ with **zero runtime dependencies**. You supply a compatible vLLM installation or container and the model weights.

```text
clients / agents                           unified-memory host
  console   -+
  summaries -+-> priority proxy :8080 -------------> vLLM :8000
  batch     -+     | bounded slots, FIFO + aging         ^
                   |                                     | models + tiny chat
                   +-> SQLite (WAL)                health canary
                        |                                |
                        +-> stats / stdio MCP            +-> RAM + swap counters

profile.toml -> preflight -> render shell or Docker command -> launch vLLM
```

## 60-second quickstart

From a checkout, install the package and generate a starter pair of files. Rendering and preflight work without a GPU or a running engine.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
spark-serve init demo
spark-serve render demo/profile.toml
spark-serve preflight demo/profile.toml --json
```

The starter uses a **placeholder checkpoint**. Edit `demo/profile.toml` to match a model you can load, including quantization and attention geometry. Check that `demo/config.toml` points at the same port. Review the preflight result before starting the engine.

```sh
spark-serve preflight demo/profile.toml
spark-serve render demo/profile.toml --output demo/start.sh
./demo/start.sh
```

Once the engine is ready, start the proxy in another terminal with the same environment active.

```sh
spark-serve canary --config demo/config.toml
spark-serve proxy --config demo/config.toml
```

Send a request through the proxy from a third terminal.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Spark-Caller: console' \
  -d '{"model":"model","messages":[{"role":"user","content":"Say hello"}],"max_tokens":64}'
spark-serve stats --config demo/config.toml
```

## CLI reference

Every subcommand also works with `python -m spark_serve`. Paths for `profile` and `database` in a config resolve relative to the config file. Use `--help` on a subcommand for its options.

| Command | Behavior |
| --- | --- |
| `init [DIR]` | Write `profile.toml` and `config.toml` in DIR (default current directory). Refuse to overwrite either file. |
| `render PROFILE [--format shell\|docker] [-o FILE]` | Print the launch command or write it with `--output`. Shell output is executable when written to a file. |
| `preflight PROFILE [--cache-dir DIR] [--json]` | Check available RAM, swap, estimated footprint, free cache space and a temporary port bind. |
| `proxy [--config FILE]` | Start the proxy. Defaults to `config.toml`. |
| `canary [--config FILE] [--upstream URL] [--model ID]` | Emit JSON. Probe the first advertised model by default. The URL flag overrides the config. |
| `stats [--config FILE \| --db FILE] [--json]` | Show per-caller totals, latency percentiles and mean queue time. Defaults to `usage.sqlite` in the current directory. |
| `mcp [--config FILE] [--profiles-dir DIR]` | Serve read-only tools over stdin and stdout. |

Preflight and canary return **0** for success or warnings and **1** for a failed check. Invalid arguments, unreadable config or setup errors return **2**.

## Profile reference

Start with the [reasoning profile](src/spark_serve/profile.toml) or the [small model with two adapters](examples/fast.toml). JSON files with the same keys work on every supported Python version. Python 3.11+ uses `tomllib`. On 3.10 the portable TOML reader handles the supplied examples, one scalar per line, bare keys, comments and one-level tables. Use JSON for more complex keys on 3.10.

| Setting | Default | Meaning |
| --- | --- | --- |
| `model`, `served_model_name` | Required | Checkpoint ID or path, then the name clients request. |
| `thinking_alias`, `nothink_alias` | Omitted | Extra served names for the same model. Proxy policy selects the chat template behavior. |
| `reasoning_parser`, `enable_reasoning` | Omitted, false | Pass the checkpoint's parser. Set the boolean only for servers requiring the older `--enable-reasoning` flag. |
| `quantization` | `none` | `fp8` emits `--quantization fp8`. `nvfp4` selects the `modelopt_fp4` backend for compatible checkpoints. `none` omits the flag. |
| `dtype`, `kv_cache_dtype` | `auto`, `auto` | Model dtype also accepts `float16`, `bfloat16`, `float32`. Cache dtype also accepts `fp8`. |
| `parameters_b` | Omitted | Billions of stored parameters for weight sizing. Omission produces a warning. |
| `num_layers`, `num_kv_heads`, `head_dim` | 48, 8, 128 | Attention dimensions for cache sizing only. |
| `max_model_len`, `max_num_seqs` | 32768, 4 | Context tokens per sequence and maximum concurrent sequences. |
| `max_num_batched_tokens` | 4096 | Token work per scheduler iteration. Must be at least the sequence count. |
| `gpu_memory_utilization` | 0.75 | Fraction of memory available to this engine, greater than zero and at most one. |
| `tensor_parallel_size` | 1 | Number of tensor-parallel ranks. Keep 1 for a single GPU. |
| `enable_lora`, `max_loras`, `[lora_modules]` | false, 1, empty | Enable LoRA, bound distinct adapters per batch, and map adapter names to paths or IDs. |
| `host`, `port` | `127.0.0.1`, 8000 | Listen IP or localhost, and port 1 to 65535. |
| `docker_image` | `vllm/vllm-openai:latest` | Pin a compatible image tag or digest for reproducible launches. |

Both renderers quote arguments for a POSIX shell and sort adapter names. Docker output uses `--gpus all --ipc=host` and publishes only the configured address and port. The engine listens on all interfaces inside the container. Use an image with the `vllm` executable, compatible GPU support and access to the checkpoint. For local weights or adapters, mount their directories at the paths used in the profile. Rendering never executes the result.

## Priority proxy

Use the [example config](src/spark_serve/config.toml) as a starting point. The proxy listens on `127.0.0.1:8080` by default. The default upstream is `http://127.0.0.1:8000/v1`. An HTTP or HTTPS base URL may include a path prefix and an optional trailing `/v1`.

```toml
profile = "profile.toml"
upstream = "http://127.0.0.1:8000/v1"
database = "usage.sqlite"
max_in_flight = 2
max_queue = 64
queue_timeout_s = 90
aging_s = 20
upstream_timeout_s = 180
compaction_max_tokens = 512
default_priority = "batch"

[callers]
console = "interactive"
digest = "compaction"
worker = "batch"
```

Send one `X-Spark-Caller` header with a case-sensitive caller ID. The table controls priority. Missing headers use `anonymous`, and unmapped IDs use `default_priority`. Use short IDs starting with a letter or digit. The remaining characters may also include `_.:@/-`, up to 128 characters in total. **Caller IDs are self-reported.** Keep the proxy on a trusted interface. If sharing it across trust boundaries, put authentication and caller assignment in front of it. The proxy forwards `Authorization` and `Accept` to the configured upstream and consumes the caller header locally.

| Order | Class | Policy |
| --- | --- | --- |
| 1 | `interactive` | Highest priority for human-facing chat. |
| 2 | `compaction` or `summary` | Force thinking off for chat, preserve other template arguments, and apply the optional token ceiling. |
| 3 | `batch` | Lowest initial priority for background jobs. |

- The scheduler never interrupts running work. Each free slot goes to the highest effective priority, FIFO on ties. Each `aging_s` of waiting promotes a request by one level. A batch job reaches the top after two intervals. Set `queue_timeout_s` above that time if you want both promotions to take effect.
- `max_in_flight` limits concurrent upstream requests. `max_queue` counts only waiting requests. Setting it to zero rejects work when every slot is occupied. Full queues return HTTP 429 with `Retry-After: 1`. Expired waiters get 504. Transport errors and upstream 5xx responses produce a JSON 502. Upstream 4xx responses pass through.
- Both `POST /v1/chat/completions` and `POST /v1/completions` accept JSON with a model and a content length. `max_request_bytes` defaults to 16 MiB. Buffered responses are limited to 64 MiB. `GET /v1/models` shares the slot limit.
- With `"stream": true`, SSE bytes are flushed as they arrive. A stream owns its slot until EOF or disconnect. `upstream_timeout_s` bounds socket inactivity. If a stream fails after headers, the connection closes and accounting records the error.
- On chat requests the proxy sets `chat_template_kwargs.enable_thinking` to true for the thinking alias and false for the non-reasoning alias. Compaction always forces false. It routes requests for the configured base name or either alias to `nothink_alias` when available. Other models and adapters keep their names. Text completions receive the token ceiling only. Omitting `compaction_max_tokens` disables the cap. Smaller limits supplied by clients are kept.

The proxy records each completion request in a local SQLite database in WAL mode. SQLite can maintain shared-memory and WAL files beside the database, including during reads. Rows include UTC start and finish times, caller, original priority, routed model, HTTP status, queue wait, total latency and prompt/completion token counts. Accounting excludes request content and credentials. Token counts come from `usage` and default to zero when absent. For streaming, request `"stream_options":{"include_usage":true}` on engines that support it. Stats include failures, use nearest-rank p50/p95 and measure total latency through the last response write, including queue time. Model listings are excluded.

## DGX Spark / GB10 unified-memory tuning

The CPU and GPU share **128 GB of unified memory**. The OS, file cache, client processes, model weights, activations, and KV cache all compete for the same pool. A high `gpu_memory_utilization` can leave too little room for a prompt burst or another process. Start near the example's 0.75 on an otherwise quiet host, measure under your real load, and leave more headroom if pressure grows. This setting applies per engine. Budget all engines together.

### Size a profile before loading it

```text
weights = parameters_b * 1,000,000,000 * bytes_per_weight
KV      = 2 * num_layers * num_kv_heads * head_dim * cache_bytes
            * max_model_len * max_num_seqs
limit   = min(available RAM, total RAM * gpu_memory_utilization)
```

The factor of two accounts for keys and values. The example uses about **32.6 GiB** for 35 billion FP8 weights and **24 GiB** for four full 32,768-token sequences with a two-byte cache. Halving context or concurrency halves the estimated cache. Use the checkpoint's KV head count, which can be smaller than its query head count.

This is a full-context planning estimate. Actual allocation depends on cache blocks, shared prefixes, attention architecture, runtime workspaces, quantization metadata, graphs and adapters. The estimate assumes two bytes for `auto`, FP16 or BF16, four for FP32, one for FP8 and half a byte per NVFP4 weight. A weight format does not automatically change the cache dtype. The estimate covers the whole model across ranks.

Preflight fails if the combined estimate exceeds the limit, cache space cannot hold a fresh copy of the estimated weights, or the port cannot bind. It warns above 90% of the limit, on existing swap use, or if the configured budget exceeds available memory. It checks the nearest existing parent of `--cache-dir`, defaulting to `HF_HUB_CACHE`, then `HF_HOME`, then the user's cache directory. A cached model may need less additional space. Preflight never downloads files, starts the server or alters swap.

### Tune under load

1. **Choose a supported checkpoint.** FP8 saves about half the weight memory of a two-byte format. NVFP4 can halve it again, with different kernel requirements and possible accuracy tradeoffs. Verify the server's quantization backend and evaluate both on representative prompts.
2. **Set a realistic context window.** Include prompt and output tokens. Increase `max_num_seqs` gradually. Large prefill bursts can delay decoding, so tune `max_num_batched_tokens` separately and check that your server supports chunked prefill when the batch budget is below the context window.
3. **Keep adapters bounded.** Give each adapter a distinct name under `[lora_modules]` and request it through the model field. Raise `max_loras` only when concurrent requests need more distinct adapters. Watch memory during adapter changes.
4. **Protect summaries.** A reasoning model can consume its entire `max_tokens` budget before writing the summary. Route summary jobs through a compaction caller such as `digest` and use a checkpoint whose chat template honors `enable_thinking=false`. Aliases share weights. Direct engine calls bypass the proxy's template policy.
5. **Watch the tail.** Compare queue wait and p95 latency with the canary. Rising queue time with stable direct latency suggests contention. Long pauses between tokens, erratic first-token times, growing swap and a slow direct canary together suggest memory pressure. Reduce concurrency, context or the engine budget and recheck before increasing load.

### Interpret the swap canary

```sh
spark-serve canary --config demo/config.toml --timeout-s 15 \
  --max-latency-ms 5000 --min-available-gib 8 \
  --max-swap-used-gib 1 --max-vllm-swap-mib 0
```

The canary checks `GET /v1/models`, then times a one-token chat completion against that API. Run it on the engine host for meaningful memory readings. The JSON report includes an overall `status` and named `checks`, each with a status, message and details.

- **ok** means the API replied and observed counters are within the supplied limits.
- **warn** covers a slow completion, low available RAM, high host swap, missing counters or no visible engine processes. A host can have old pages in swap even while serving quickly.
- **fail** covers failed API probes or engine swap above the threshold. The default flags any observed engine swap.

On Linux, host counters come from `/proc/meminfo`. The process check scans visible numeric `/proc` entries for vLLM or EngineCore in the command line and sums `VmSwap` from each matching status file. This measures swapped process pages separately from resident memory. It does not measure swap I/O rate. Permissions or container isolation can hide processes. On macOS, `sysctl` and `vm_stat` provide approximate host readings and per-process swap is reported as unsupported.

## Read-only MCP

Configure a stdio client to run this command.

```sh
python -m spark_serve mcp --config demo/config.toml --profiles-dir demo
```

The server reads one JSON-RPC 2.0 message per line. It supports `initialize`, `ping`, `tools/list` and `tools/call`. Notifications have no response. The profile directory defaults to the config's directory or the current directory.

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"example","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"spark_serve_render_profile","arguments":{"profile":"profile.toml","format":"docker"}}}
```

| Tool | Result |
| --- | --- |
| `spark_serve_health` | Model list availability and host checks. Uses GET only. Use the CLI canary to measure generation latency. |
| `spark_serve_stats` | Aggregates from the configured database, or an empty list if absent. |
| `spark_serve_list_profiles` | Valid TOML and JSON profile filenames directly in the configured directory. Symlinks are excluded. |
| `spark_serve_render_profile` | Launch text for a listed filename. Optional `format` defaults to `shell`. |

The tools cannot start an engine, change configuration or override the upstream URL or database path. The host memory checks may invoke the system counter utilities on macOS.

## Development and testing

```sh
python -m pip install -e . pytest ruff mypy
pytest -q
ruff check .
ruff format --check .
mypy --strict src tests
```

Tests run in-process HTTP servers on `127.0.0.1` with ephemeral ports. When the environment denies local binding, a socket-pair transport runs the same threaded handlers. The suite uses simulated host counters and an in-process model API. No external service, model download or GPU is needed. CI covers Python 3.10, 3.12 and 3.13.

[MIT license](LICENSE)
