# KV Cache Simulator

`kvcache-simulator` runs the KVCache.AI hit-rate simulator locally on JSONL traces. It uses the same model accounting formulas as the KV Cache Size Calculator and the same prefix-aware hit-rate semantics as the KV Cache Hit Rate Simulator.

## Installation

```bash
pip install kvcache-simulator
```

The default simulation backend compiles and runs a bundled C++ replay core on first use. You need a local C++ compiler such as `c++` or `clang++`. If a compiler is not available, use `--backend python`.

## Quick Start

```bash
kvcache-simulator run \
  --trace trace.jsonl.gz \
  --model glm-5.2 \
  --kv-precision fp8_int8 \
  --indexer-precision fp4_int4
```

The default output is a readable table. Use `--format json` when another script needs to consume the result.

```bash
kvcache-simulator run \
  --trace trace.jsonl.gz \
  --model deepseek-v4-pro \
  --kv-precision fp8_int8 \
  --indexer-precision fp4_int4 \
  --format json \
  --output result.json
```

List supported model ids:

```bash
kvcache-simulator list-models
```

`python -m kvcache_sim ...` also works, but the installed CLI command is preferred.

`run` is the main command. It evaluates the selected trace across a set of KV cache memory budgets. `sweep` is kept as an alias for users who prefer benchmark terminology.

## Input Trace Format

Input is JSONL or JSONL.GZ, one request per line. The minimal accepted format is:

```json
{"block_size":64,"hash_ids":[2001,2002],"input_length":128}
```

Required fields:

- `hash_ids`: cache block identities in request-prefix order.
- `input_length`: prefill input token count for this request.
- `block_size`: source-native block size. It can be omitted only when `--block-size` is provided.

Optional fields:

- `timestamp`: ignored by the simulator. Requests are replayed in file order, so sort production traces by timestamp before running the command.
- `output_length`: ignored by the hit-rate denominator. Generated output matters only if it appears later in another request's `hash_ids`.
- `block_tokens`: advanced field for exact per-block token weights. If present, it must be a positive integer list with the same length as `hash_ids`.

`--block-size` is only a fallback for records that omit `block_size`. If any record declares `block_size`, the trace-declared value is used and overrides the CLI fallback for the whole trace.

## Options

| Option | Meaning |
| --- | --- |
| `--trace PATH` | JSONL/JSONL.GZ trace path, or `-` for stdin. |
| `--model ID` | Model id from the bundled KV Cache Size Calculator model catalog. Use `kvcache-simulator list-models` to list ids. |
| `--kv-precision ID` | KV cache precision: usually `bf16_fp16`, `fp8_int8`, or `fp4_int4`. Defaults follow the web calculator. |
| `--indexer-precision ID` | Indexer cache precision for models with an indexer cache, such as DeepSeek V4 / GLM / MiniMax M3. |
| `--include-draft-kv-cache` | Include draft/MTP KV layers when the selected model defines them. Default is off. |
| `--block-size N` | Fallback block size when trace records omit `block_size`; trace-declared `block_size` overrides it. |
| `--estimate-tokens N` | Override the token count used for token-dependent bytes/token formulas. By default the trace average input length is used. |
| `--budgets-gib A,B,C` | Comma-separated KV cache memory budgets in GiB. Default matches the web budget sweep: `1,2,4,...,16384`. |
| `--policies fifo,lru,optimal` | Eviction policies to simulate. Defaults to all three. |
| `--backend cpp\|python` | Simulation backend. Default is `cpp`; use `python` for debugging or machines without a compiler. |
| `--jobs N` | Number of worker processes for the Python backend. The C++ backend runs one batch process and ignores this option. |
| `--no-progress` | Disable terminal progress output. Progress is written to stderr only when stderr is interactive, so JSON stdout stays valid. |
| `--format table\|json` | Output format. Default is `table`. |
| `--output PATH` | Write output to a file. Default `-` prints to stdout. |
| `--max-records N` | Debug/testing limit: stop after N valid requests. |
| `--max-events N` | Debug/testing limit: stop after N trace blocks. |

## Output Semantics

- Hit rate is measured over the last 50% of requests.
- Budget points that do not fill the cache before that measurement window are omitted, because they are not under memory pressure yet.
- Hit tokens count only the longest continuous cached prefix of each request. If a middle block misses, later blocks in that same request do not count as prefill hits even if their ids are already cached.
- `speedup` is an ideal prefill-only upper bound: `1 / (1 - hit_rate)`. `1.0x` means no-cache prefill throughput where every prefill input token is computed. It does not include decode, KV lookup, network, batching, scheduling, or memory bandwidth overhead.

## Performance Notes

The default C++ backend runs all cache-budget points in one batch after loading the trace and building the prefix trie once. This is usually faster than the Python backend, especially on large traces.

`--jobs` applies only to the Python backend. It parallelizes independent `(policy, cache budget)` simulation tasks. More jobs are not always faster: the default budget sweep has only a small number of budget points, tasks have uneven runtimes, and large traces can become memory-bandwidth limited.

## Limits

The browser version caps uploads to protect the UI. This local package does not use that browser cap, but the C++ backend currently stores trace events and prefix node indexes in 32-bit arrays, so it supports at most `2^32 - 1` block events. In practice, memory and runtime are usually the real limits before that.

## Web UI (the easy way)

```bash
python webapp.py        # Windows: double-click start.bat
```

Opens `http://127.0.0.1:8765`. Pick or upload a request log, set the cache sizes (sensible defaults are filled in), click Run. All computation happens in the Python process; the page only draws it. No packages to install (standard library only). "Download as single-file HTML" saves a result that needs no backend.

The same server also exposes `/sweep`, a single-tier hit-rate sweep over a
registered trace (the `kvcache-simulator run` semantics). It parses the trace
once, caches the prefix tree on disk, then replays every (policy, budget) task
in the native C++ batch core. `pip install ziglang` is enough to build that
core when no `c++`/`clang++` is on PATH. Identical requests hit a result cache.
Both pages are backed by the same process; the header links them.

It listens on 127.0.0.1 only by default. `--host 0.0.0.0` exposes it to the network; there is no login, so only do that on a trusted network.
## Where does the trace come from?

You do not have to collect anything new, and you do not need production access to try the tools.

1. **Real public traces (no collection needed).** Mooncake publishes production traces in exactly this format (`hash_ids`, `input_length`, `output_length`, `timestamp`; blocks are 512 tokens): [conversation](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces), toolagent, and synthetic. Pass `--block-size 512` because the file does not declare it.
   ```bash
   curl -L -o conversation_trace.jsonl https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl
   kvcache-simulator tiered --trace conversation_trace.jsonl --block-size 512 --model kimi-k3 --l2-gib 32 --l2-state-gib 64 --l3-gib 64 256 1024 4096
   ```
2. **Your own traffic, from logs you already have: `make-trace`.**
   ```bash
   # SGLang request log. Start the server once with:  --log-requests --log-requests-level 3 --log-requests-format json --log-requests-target /var/log/sgl
   kvcache-simulator make-trace --format sglang-log --input /var/log/sgl/*.log --block-size 64 -o my_trace.jsonl
   # OpenAI-style chat JSONL ({"messages":[...]} or {"prompt":"..."} per line)
   kvcache-simulator make-trace --format openai-chat --input chats.jsonl --block-size 64 -o my_trace.jsonl
   # exact token counts: point at the model folder (needs `pip install transformers`)
   kvcache-simulator make-trace ... --tokenizer /path/to/Kimi-K3
   ```
   Prompt text is only used to build block ids; the output file contains hashes and lengths, not text. Level 2 logging truncates prompts at 2048 characters, so those rows are detected and dropped; use level 3. Without `--tokenizer` the default is about 4 characters per token: sharing structure is right, absolute sizes are approximate.
3. **Nothing yet:** `examples/gen_agent_trace.py` writes a synthetic agent-style trace to try the commands.
## Multi-tier replay: host memory + 3FS (`tiered`)

`kvcache-simulator tiered` replays a trace through the two tiers below the GPU in SGLang HiCache, for hybrid KDA + MLA models such as Kimi K3. The single-tier `run` command is unchanged.

```bash
python examples/gen_agent_trace.py examples/agent_trace.jsonl     # synthetic long-session trace; use your own for real work

kvcache-simulator tiered \
  --trace examples/agent_trace.jsonl --model kimi-k3 \
  --l2-gib 4 --l2-state-gib 8 \
  --l3-gib 1 4 8 16 32 64 \
  --write-policy write_through
```

What it models, each item traced to SGLang source (references in `kvcache_sim/tiered.py`, `HICACHE_NOTES`):

- **A prefix is reusable only where KV *and* a KDA state both exist.** KV pages are matched consecutively and stop at the first miss; the KDA state must sit exactly at the end of the restored prefix. `KV-only` in the output is what a plain simulator would report; the gap to `hit` is `wasted`.
- **3FS keeps two separate page pools** (KV and state), each `file_size // bytes_per_page` entries, each with a plain LRU and **no prefix protection**, so an ancestor page can be evicted and strand its children. One K3 state is about 428 MiB, roughly 254 KV pages.
- **Write policies** `write_through` (threshold 1), `write_through_selective` (threshold 2), `write_back` (only when host evicts).
- **Checkpoint placement**: level 2 puts a state at the end of each request and at the divergence point from an earlier request; level 3 adds an interval grid. `--max-states-per-path` is a soft cap.
- **Prefetch threshold**: a 3FS-only KV span shorter than `--prefetch-threshold` tokens is not fetched.

What it does **not** model: bandwidth, latency, prefetch timeouts, the GPU tier, concurrency, multi-rank sync, or how many requests share the host at once. `3FS read` reports bytes read from 3FS, not time. Treat the result as a hit-rate estimate, not a throughput prediction.

### Visual report

```bash
kvcache-simulator tiered-report \
  --trace examples/agent_trace.jsonl --model kimi-k3 \
  --l2-gib 4 --l2-state-gib 8 \
  --l3-gib 1 4 8 16 32 64 --timeline-l3-gib 16 \
  -o tiered_report.html
```

Writes one self-contained HTML file (no network, no extra packages). It shows hit rate vs 3FS size split into host-only and needs-3FS, where the lost reuse goes (including KV that is cached but unusable because no KDA state sits at that boundary), how many bytes 3FS has to serve, a per-request timeline of hit rate and tier occupancy, and the same run under other write policies and checkpoint levels. Every number comes from `simulate_tiered`; the page only draws it.
Useful flags: `--no-state` (plain KV model, for comparison), `--protect-prefix` (what-if: leaf-first eviction in 3FS, which real 3FS does not do), `--l3-state-gib` (size the state file separately), `--state-precision bf16_fp16` (halves the state), `--kv-precision fp8_int8`.

Tests: `python -m unittest tests.test_tiered tests.test_tiered_properties`; `python tests/diff_rankmetadata.py` compares the LRU against SGLang's real `RankMetadata` class (needs the sglang checkout at the path written in that file).
## Development

The package bundles two files under `src/kvcache_sim/resources/`: `models.yaml`, a copy of `data/kv_cache_calculator/models.yaml`, and `kv-cache-lab-native-sim.cc`, the batch C++ core the `cpp` backend compiles on first use (it takes `--policy batch --capacities ... --policies ...`; the single-budget `scripts/kv-cache-lab-native-sim.cc` serves the site's precompute pipeline). After changing the catalog run `scripts/sync-simulator-resources.sh`; the test suite checks that the bundled copy matches.

```bash
pip install -e ./packages/kvcache-simulator
pytest packages/kvcache-simulator
```
