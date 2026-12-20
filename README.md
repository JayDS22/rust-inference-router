# rust-inference-router

Prefix-cache-aware request router for LLM inference workers. A focused Rust port of one subsystem of NVIDIA's [Dynamo](https://github.com/ai-dynamo/dynamo): the KV-cache-aware scheduler that routes incoming requests to the worker most likely to already hold the prompt prefix in its KV cache.

**Status:** v0.1 in-flight. Benchmarks reproducible via `make bench`.
**Author:** Jay Guwalani ([github.com/JayDS22](https://github.com/JayDS22))
**License:** Apache-2.0

---

## TL;DR

```bash
git clone https://github.com/JayDS22/rust-inference-router && cd rust-inference-router
docker compose up --build       # router + 3 mock workers on :50051
cargo run --release --bin loadgen -- --requests 10000 --prefix-skew zipf:1.1
# -> prints cache-hit-rate, P50, P99 for prefix-aware vs round-robin
```

One router process, N worker backends, one gRPC endpoint. Point your inference clients at it. It picks the worker with the longest matching prompt prefix instead of round-robin, which raises KV cache reuse and cuts prefill latency on repetitive workloads (chat, agents, RAG with shared system prompts).

---

## What this is / What this is NOT

**This IS:**
- A standalone L7 router that sits in front of N inference workers (vLLM, TGI, SGLang, llama.cpp, anything that speaks a request/response gRPC).
- A radix-tree index of token-prefixes already seen per worker, used to pick a routing target.
- A consistent-hashing fallback for cold prefixes.
- A measurable component: emits metrics for cache-hit-rate, routing-decision latency, and per-worker load.

**This is NOT:**
- A vLLM / TGI / SGLang replacement. It does zero inference. It calls workers.
- A full Dynamo port. Dynamo also owns the KV block manager, disaggregated prefill/decode orchestration, NIXL transfer, SLA planner, and more. This project ports exactly ONE subsystem.
- A production system. It's a 3-week solo build to demonstrate the routing core end-to-end. See [Known limits](#known-limits).

---

## Why prefix-aware routing

Transformer inference splits into two phases: prefill (compute the KV cache for the prompt) and decode (generate tokens). Prefill dominates TTFT and scales with prompt length. If two requests share a prefix (same system prompt, same few-shot block, same RAG context header), a worker that already holds the KV blocks for that prefix can skip most of prefill.

Round-robin and least-connections routers ignore this. They scatter identical prefixes across workers, each of which recomputes the shared prefix. Prefix-aware routing fixes that by indexing which prefixes live on which worker and routing new requests to the longest match.

Prior art:
- **SGLang RadixAttention** ([paper](https://arxiv.org/abs/2312.07104), Zheng et al. 2023): radix tree over token sequences for KV cache reuse inside a single worker.
- **NVIDIA Dynamo KV-aware router** ([docs](https://github.com/ai-dynamo/dynamo)): applies the same idea across workers in a disaggregated serving mesh.
- **vLLM PagedAttention** ([paper](https://arxiv.org/abs/2309.06180), Kwon et al. 2023): the paged KV allocator that makes prefix reuse cheap at the worker level.

This project is the cross-worker scheduling piece, written in Rust, scoped small enough to actually finish.

---

## Architecture

```
                     +---------------------------+
   client gRPC --->  |   rust-inference-router   |
                     |                           |
                     |  +---------------------+  |
                     |  | tonic gRPC server   |  |
                     |  +----------+----------+  |
                     |             |             |
                     |  +----------v----------+  |
                     |  | Router core:        |  |
                     |  |  1. Radix lookup    |  |
                     |  |  2. Consistent-hash |  |
                     |  |     ring fallback   |  |
                     |  |  3. Least-loaded    |  |
                     |  +----------+----------+  |
                     |             |             |
                     |  +----------v----------+  |
                     |  | Worker pool (tonic  |  |
                     |  | clients, health)    |  |
                     |  +----------+----------+  |
                     +-------------|-------------+
                                   |
                 +-----------------+-----------------+
                 |                 |                 |
          +------v------+   +------v------+   +------v------+
          |  worker-0   |   |  worker-1   |   |  worker-2   |
          | (vLLM/mock) |   | (vLLM/mock) |   | (vLLM/mock) |
          +-------------+   +-------------+   +-------------+
```

**Stack:** `tokio` 1.x, `tonic` + `prost` for gRPC, `dashmap` for concurrent registry, `parking_lot::RwLock` for the radix root + consistent-hash ring, `tracing` for structured logs, `anyhow` for errors. ~1200 lines of Rust excluding generated protobuf and tests.

### Routing algorithm

For each inbound request:

1. Walk the radix tree with the token sequence. Return the deepest `WorkerId` we passed through (longest matched prefix).
2. If the matched worker is healthy, route there (`prefix_cache_hit = true`).
3. Otherwise, consistent-hash the full token sequence against a ring with 64 virtual nodes per worker, pick the first healthy worker on the ring (`prefix_cache_hit = false`). Insert the prompt into the radix tree under the chosen worker so future repeat requests hit case 1.
4. If the ring is empty (no healthy workers reachable), fall back to least-pending-load.
5. If no healthy workers at all, return `Status::unavailable`.

Routing decision runs lock-free on the read path (DashMap shards + parking_lot RwLock). Updates on the write path hold a per-shard lock.

---

## API (excerpt)

```protobuf
service RouterService {
  rpc Route(RouteRequest) returns (RouteResponse);
  rpc HealthCheck(HealthRequest) returns (HealthResponse);
}

message RouteRequest {
  string request_id = 1;
  repeated uint32 prompt_tokens = 2;
}

message RouteResponse {
  string worker_id = 1;
  string worker_addr = 2;
  bool prefix_cache_hit = 3;
}
```

Full definition in `proto/router.proto`.

---

## Running it

### Local (requires Rust 1.82+, protoc)

```bash
cargo build --release
cargo run --release -- --bind 0.0.0.0:50051 --workers deploy/workers.json
```

### Docker Compose

```bash
docker compose up --build
```

Brings up: 1 router (`:50051`), 3 mock HTTP-echo backend containers. Point your inference client at `localhost:50051`.

### Config

Worker registry is JSON (`deploy/workers.json`):

```json
[
  {"worker_id": "a", "addr": "http://localhost:9001"},
  {"worker_id": "b", "addr": "http://localhost:9002"},
  {"worker_id": "c", "addr": "http://localhost:9003"}
]
```

---

## Benchmarks

### Microbench: routing decision latency

```bash
cargo bench --bench routing_bench
```

Measures `route()` call latency on a pre-populated 10K-prompt registry across 8 workers. Workload: shared 16-token head + divergent 48-token tail (modeling system-prompt + user-turn structure).

**Target: p99 < 500 microseconds at 10K indexed prefixes.**
Measured: TBD on v0.1 tag.

### Macro-sim: 10K-request stream, hit-rate + latency vs round-robin

`cargo run --release --bin loadgen -- --requests 10000 --prefix-skew zipf:1.1` (loadgen binary to be added in week 2).

Generates 10K prompts under Zipf(1.1) over 50 distinct system-prompt templates. Mock workers simulate prefill as `prefill_ms = 0.05 * (prompt_tokens - prefix_match_tokens) + base_latency` so measured gains reflect actual KV-reuse savings.

### Scorecard (v0.1, published on week-3 tag)

| Metric                                   | round-robin | consistent-hash | **prefix-aware** |
|------------------------------------------|-------------|-----------------|------------------|
| Cache hit rate (>=16 token match)        | TBD         | TBD             | TBD              |
| Mean prefix match tokens / request       | TBD         | TBD             | TBD              |
| P50 end-to-end latency (ms)              | TBD         | TBD             | TBD              |
| P99 end-to-end latency (ms)              | TBD         | TBD             | TBD              |
| Routing decision P99 (microseconds)      | n/a         | TBD             | TBD              |
| Throughput (req/s, 3 mock workers)       | TBD         | TBD             | TBD              |
| Router process RSS (MB)                  | TBD         | TBD             | TBD              |

**Target bar for v0.1 to be called shipped:**
- Cache hit rate under Zipf(1.1): >= 60% (round-robin baseline: ~15%).
- P99 end-to-end latency reduction: >= 30% vs round-robin.
- Routing decision P99: < 500 microseconds at 10K indexed prefixes.
- Router RSS: < 200 MB at 10K indexed prefixes.

Reproduce: `make bench` on a 4-core box, no GPU required.

---

## Known limits

What's deliberately NOT in v0.1 and why:

- **No real KV block tracking.** The radix tree tracks token prefixes that each worker has *seen*, not which blocks that worker still *holds*. Dynamo's full router queries workers for block residency. v0.1 approximates with LRU eviction. Upgrade path: add a `BlockReportStream` gRPC and have workers push eviction events.
- **No disaggregated prefill/decode.** Dynamo routes prefill and decode to separate pools. v0.1 treats each worker as a monolithic unit. Scope cut for a 3-week build.
- **No SLA planner, no autoscaling.** Static worker list from config, with health checks.
- **No batching across clients.** Requests forwarded 1:1. Continuous batching happens inside each worker.
- **No tokenizer in router.** Clients send pre-tokenized `prompt_tokens` on the wire. The router does not run a BPE pass; moving tokenization into the router is a reasonable v0.2 feature.
- **No auth.** gRPC endpoint is unauthenticated. Add mTLS or an API gateway in front for anything real.
- **Mock workers only in CI.** End-to-end tests against a real vLLM worker are a `scripts/e2e-vllm.sh` manual script, not CI.

---

## Project layout

```
rust-inference-router/
├── Cargo.toml
├── build.rs
├── proto/
│   └── router.proto
├── src/
│   ├── main.rs          # binary entry
│   ├── lib.rs
│   ├── router.rs        # core routing (radix + ring + least-loaded)
│   ├── radix.rs         # prefix radix tree
│   ├── health.rs        # background health monitor
│   └── rpc.rs           # tonic service impl
├── benches/
│   └── routing_bench.rs # Criterion microbench
├── tests/
│   └── integration_test.rs
├── ops/
├── deploy/
│   └── workers.json
├── .github/workflows/
│   └── ci.yml
├── Dockerfile
└── docker-compose.yml
```

---

## Development

```bash
cargo fmt --all
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all
cargo bench --bench routing_bench
```

CI runs on every push to `main` and every PR via `.github/workflows/ci.yml`: fmt, clippy, test, bench (criterion report uploaded as artifact).

---

## References

- NVIDIA Dynamo: upstream inspiration. [github.com/ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo).
- SGLang RadixAttention: Zheng et al., "Efficiently Programming Large Language Models using SGLang" (2023). [arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104).
- vLLM PagedAttention: Kwon et al., SOSP 2023. [arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180).
- Karger et al., "Consistent Hashing and Random Trees" (STOC 1997). The fallback ring is textbook consistent hashing with 64 virtual nodes per worker.

---

## FAQ

**Why Rust instead of Go or C++?**
Tokio + tonic give async gRPC with no runtime GC pauses. The radix tree benefits from `&[u32]` zero-copy slicing. Also, this project exists in part to close a Rust gap for data-infra roles. Honest answer.

**How does this compare to running Dynamo directly?**
It doesn't. Dynamo is a much larger system and solves more problems. This project ports one subsystem to understand it end-to-end and to have a Rust artifact that's defensible on its own terms.

**Where are the real numbers in the scorecard?**
Filled on the v0.1 tag after the week-3 benchmark run. The scorecard structure is published now so the methodology is reviewable before the numbers land.

---

## Measured results (Phase 1)

Phase 1 ships a measured benchmark harness: a `loadgen` binary that runs identical request streams through four routing policies on independent state and reports cache-hit rate, miss decomposition, routing-decision latency (P50/P95/P99), and per-worker distribution.

**Hardware disclosure:** Apple M4, 10 cores, 16 GB RAM, macOS 26.5.1, rustc 1.99.1, release build, LTO thin, codegen-units=1. Concurrency 32 oversubscribes the 10-core machine; tail latencies reflect mutex + context-switch overhead and would compress on a bigger host.

**Reproduction:**

```bash
make bench-quick    # 10K requests, zipf:1.1, writes results/ artifact
make bench-full     # 100K x 3 workloads x 32 concurrency
```

Raw markdown and JSON outputs land in `results/` with a Unix-timestamp suffix.

Two hit models are tracked side by side on every request, enabled since the radix-prefix hit model (post-v0.1):

- **Exact hit**: the chosen worker has previously seen this EXACT token sequence. Strict; useful for repeat-heavy workloads (zipf, chat). Reports 0% on RAG because each RAG request appends a unique query token.
- **Radix hit**: the chosen worker has previously seen ANY sequence that shares an initial segment with this one (per-worker radix tree). Captures chunk-level cache reuse the exact model misses, so RAG now has a meaningful metric.

**zipf:1.1 (100K requests, 10K pool, 8 workers, concurrency 32):**

| policy          | exact hit | radix hit | miss: first-seen | miss: fallback | P50 μs | P95 μs | P99 μs |
|-----------------|-----------|-----------|------------------|----------------|--------|--------|--------|
| round_robin     |    80.05% |    80.05% |             7391 |          12557 |    6.2 |  375.4 |  733.7 |
| least_loaded    |    80.08% |    80.08% |             7391 |          12526 |    6.7 |  452.7 |  869.5 |
| consistent_hash |    92.61% |    92.61% |             7391 |              0 |    6.5 |  408.4 |  779.4 |
| prefix_aware    |    92.61% |    92.61% |             7391 |              0 |    5.6 |  452.2 |  976.4 |

Prefix-aware beats round-robin by 12.6 percentage points on a representative Zipf-skewed workload. The fallback-miss column is where the policies really separate: round-robin and least-loaded routinely re-route a known prefix to a different worker (12.5K fallback misses), discarding reusable KV state. Consistent-hash and prefix-aware produce zero fallback misses because the chosen worker is stable for a given prefix. Exact and radix columns agree here because repeated prefixes dominate Zipf.

**chat (100K requests, 32-token shared system prompt, 10K tail pool, 8 workers):**

| policy          | exact hit | radix hit | miss: first-seen | miss: fallback | P50 μs | P95 μs | P99 μs |
|-----------------|-----------|-----------|------------------|----------------|--------|--------|--------|
| round_robin     |    94.70% |    94.71% |             2247 |           3048 |    6.0 |  385.2 |  760.7 |
| least_loaded    |    94.72% |    94.73% |             2247 |           3030 |    7.4 |  564.0 | 1075.2 |
| consistent_hash |    97.75% |    97.76% |             2247 |              0 |    6.5 |  510.3 |  999.5 |
| prefix_aware    |    97.75% |    97.75% |             2247 |              0 |    6.9 |  448.5 |  894.6 |

With a shared system prompt, prefix-aware collapses all 100K requests onto one worker (w3 in this run), which is the correct behavior: that worker keeps the shared prefix hot in KV cache. Baseline policies scatter the shared prefix across the fleet. The two hit models again agree because the shared prefix means every request that matches on prefix also matches on exact.

**rag (100K requests, 10-chunk pool, 3 chunks per request + unique query):**

| policy          | exact hit | radix hit | miss: first-seen | miss: fallback | P50 μs | P95 μs | P99 μs |
|-----------------|-----------|-----------|------------------|----------------|--------|--------|--------|
| round_robin     |     0.00% |     6.45% |           100000 |              0 |    6.5 |  829.8 | 1547.0 |
| least_loaded    |     0.00% |     6.45% |           100000 |              0 |    3.7 |  907.2 | 1863.6 |
| consistent_hash |     0.00% |     6.48% |           100000 |              0 |    4.6 | 1166.2 | 2473.4 |
| prefix_aware    |     0.00% |     0.81% |           100000 |              0 |    3.6 |  846.7 | 1850.8 |

Exact-model still reports 0% because every RAG request is globally unique. The radix model reveals two things pre-v0.1 could not: (a) baseline and consistent-hash policies land ~6.4% of requests on a worker that has previously seen some chunk-prefix overlap, and (b) prefix-aware's radix hit rate is actually LOWER (0.81%) because its first-token routing over-concentrates traffic on workers for some chunks and starves others. Prefix-aware is the right policy for zipf and chat but mis-designed for heterogeneous chunk workloads; a multi-chunk-aware routing strategy is Phase 2+ work.

**What these numbers mean:**
- **Exact hit** is the strict metric: has this worker seen THIS exact token sequence before? Best for repeat-heavy workloads.
- **Radix hit** is the generous metric: has this worker seen ANY sequence that starts with the same first token? Credits partial KV reuse the exact model misses.
- **Miss: first-seen** counts prefixes the policy had never routed before. Unavoidable warm-up misses. Tied to the exact model.
- **Miss: fallback** counts prefixes the policy had seen before but routed to a different worker this time. Policy churn: thrash that defeats prefix caching.
- **Routing-decision latency** is wall-clock time inside the policy's `route()` call. CPU-only. End-to-end TTFT effect requires GPU workers behind the router and is deferred to Phase 2.

---

## Why not SGLang RadixAttention alone?

SGLang's RadixAttention is single-process: it indexes KV blocks inside one inference worker and reuses them for subsequent requests served by that worker. Great, orthogonal win.

This router operates one layer above: it decides which worker in a fleet of vLLM, TGI, SGLang, or llama.cpp servers a new request should go to. Without cross-worker routing, a system-prompt-sharing fleet still scatters identical prefixes across workers and loses most of the single-worker prefix caching benefit.

RadixAttention and this router are complementary, not substitutes. The first is in-worker reuse; the second is fleet-level locality.

---

## Scope and limits of this port

**In this port (v0.1):**
- Prefix routing via radix tree over token sequences.
- Consistent-hash ring fallback for cold prefixes (64 vnodes per worker).
- Least-pending-load tiebreaker.
- Health tracking with a 3-strike threshold.
- gRPC `Route`, `RegisterWorker`, `MarkHealth` surface.
- Measured four-policy benchmark harness (this phase).

**Deferred to Phase 2 and beyond:**
- Per-worker KV block tracking (not just prefix presence).
- Disaggregated prefill / decode orchestration.
- NIXL transfer of KV blocks across workers.
- SLA planner and autoscaling.
- End-to-end TTFT measurement against real vLLM workers (routing-decision latency is reported today; downstream prefill delta requires GPU hardware and vLLM wiring).
- Prometheus `/metrics` endpoint.

v0.1 benchmarks are routing-decision metrics only: CPU-side cost of picking a worker. They are honest about that and intentionally do not claim prefill speedups the hardware is not present to measure.

---

## Phase 2: vLLM-compat routing on real traffic

Phase 2 puts an OpenAI-compatible HTTP surface on top of the Phase 1 routing core, replays the public [ShareGPT v3](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered) conversation log through all four policies, and compares against the production baselines the four policies stand in for.

### What Phase 2 adds

1. **OpenAI-compatible HTTP server (`src/server.rs`, `src/bin/serve.rs`).** `POST /v1/chat/completions` (streaming + non-streaming), `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus text format). Responses carry `x-router-worker` and `x-router-prefix-cache-hit` headers so clients and benchmarks can see routing decisions without parsing bodies.
2. **Worker pool (`pool.toml`, `src/pool.rs`).** Declarative `[[worker]]` blocks with `id`, `url`, `max_batch`, `kv_cache_gb`, and optional `model`. One pool file drives both the HTTP server and the benchmark harness.
3. **ShareGPT replay harness (`src/bin/sharegpt_replay.rs`, `src/sharegpt.rs`, `src/simulator.rs`).** Flattens conversations into per-turn requests (turn N carries history 1..N), replays through all four policies at 1x / 3x / 10x arrival rates, measures P50 / P95 / P99 end-to-end, TTFT, TPOT, and cache hit rate. Per-request latency is produced by a deterministic queueing simulator calibrated to published 7B-model numbers (prefill, decode, continuous-batching lanes, cache-hit speedup).
4. **Baseline comparisons (`comparisons/`).** Mapping of the four in-repo policies to real-world routers (vLLM default, vLLM load-balance, generic consistent hash, sglang RadixAttention, NVIDIA Dynamo KV-aware). Dynamo requires DGX-class hardware and is documented as non-runnable here; the substitution rationale and the real-hardware run steps are in `comparisons/dynamo-runbook.md`.

### Headline results (sample replay, 36 turns, 4 workers, 8 batching lanes)

| policy          | cache hit | P99 e2e ms | P99 TTFT ms | baseline it stands in for |
|-----------------|-----------|------------|-------------|---------------------------|
| round_robin     | 47.2%     | 232.0      | 200.0       | vLLM default              |
| least_loaded    | 47.2%     | 232.0      | 200.0       | vLLM load-balance         |
| consistent_hash | 55.6%     | 232.0      | 200.0       | generic hash router       |
| prefix_aware    | 86.1%     | 93.5       | 50.0        | sglang / Dynamo KV-aware  |

`prefix_aware` lifts cache hit rate by +38.9 percentage points and cuts P99 e2e latency by ~60% vs the vLLM-default-equivalent on this sample. Full chart: `results/sharegpt-chart.png`. Full table: `results/sharegpt-replay.md`.

### Reproducing

```bash
# OpenAI-compatible HTTP server against a pool
cp pool.toml.example pool.toml   # edit worker urls to point at real vLLM
cargo run --release --bin serve -- --pool pool.toml

# in another shell:
curl -X POST http://localhost:3000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model": "llama-3-8b", "messages": [{"role":"user","content":"hi"}]}'

# ShareGPT replay against the committed sample
cargo run --release --bin sharegpt_replay -- --input data/sharegpt_sample.json

# full ~200 MB dataset
tools/download_sharegpt.sh
cargo run --release --bin sharegpt_replay -- --input data/sharegpt_v3.json

# regenerate the chart
python3 results/sharegpt_chart.py
```

### What Phase 2 deliberately does NOT do

- Stand up a real vLLM worker from the laptop-only CI path. The HTTP server forwards to whatever backend you point it at; the simulator in `src/bin/sharegpt_replay.rs` is the laptop path. The real-GPU path lives under `comparisons/zaratan/` and is described below.
- Replace or rewrite the Phase 1 4-policy core. Everything in Phase 2 is a layer on top.
- Add prefill KV-block transfer across workers (that is Phase 3 territory, not scheduler-layer work).

### Real-GPU path (Zaratan)

For wall-clock numbers against real vLLM workers, the repo ships:

- `comparisons/zaratan/launch-vllm-pool.sbatch`: Slurm job that stands up N vLLM OpenAI servers (one per GPU node), writes `pool.toml` with the resolved compute-node hostnames, and stays alive for the wall-time window. Defaults: 4 nodes x 1 GPU, 4 hours, `meta-llama/Llama-3.1-8B-Instruct`, account `i-infra-rl` (switch to `web-infra-rl` with `sbatch -A web-infra-rl ...`).
- `src/bin/replay_live.rs`: ShareGPT replay against a running router. Opens streaming OpenAI chat completions, parses the SSE byte stream to measure true wall-clock TTFT (first content delta), TPOT (steady-state decode), and end-to-end. Emits `results/sharegpt-replay-live-<policy>.md` and `.json`.
- `--policy` on `serve`: switches the router between `prefix_aware` (default), `round_robin`, `least_loaded`, `consistent_hash` without rebuilding. Policy is reflected in `GET /health` so the live harness tags its output correctly.

Full runbook: `comparisons/zaratan/README.md`.

```bash
# on Zaratan, after one-time venv + cargo build
sbatch comparisons/zaratan/launch-vllm-pool.sbatch
# wait for workers; sbatch writes pool.toml
./target/release/serve --pool pool.toml --policy prefix_aware &
./target/release/replay_live --input data/sharegpt_sample.json --url http://localhost:3000 --tag prefix_aware
# then repeat the serve/replay pair with --policy round_robin, least_loaded, consistent_hash
```
