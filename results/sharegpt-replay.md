# ShareGPT replay results

Replays a ShareGPT v3 conversation log through all four Phase 1 routing policies and
measures P50/P95/P99 end-to-end latency, time-to-first-token (TTFT), time-per-output-token
(TPOT), and prefix KV-cache hit rate. Per-request latency is produced by the deterministic
queueing simulator in `src/simulator.rs` (prefill + decode, cache-hit sensitive, per-worker
busy-until queue with configurable continuous-batching lanes). Running real vLLM would
require GPUs; the simulator parameters below are calibrated to published 7B-model numbers.

Repro:
```bash
cargo run --release --bin sharegpt_replay -- --input data/sharegpt_sample.json
# full dataset (~200MB download):
tools/download_sharegpt.sh && cargo run --release --bin sharegpt_replay -- --input data/sharegpt_v3.json
```

input: `data/sharegpt_sample.json`  
replay turns: 36  
workers: 4  
worker lanes (continuous batching): 8  
base rate: 50.0 req/s  
prefill: 2000 us/token  
decode: 500 us/token  
cache speedup: 10.0x  
seed: 42

## 1x rate (50.0 req/s target)

| policy          | cache hit | P50 e2e ms | P95 e2e ms | P99 e2e ms | P50 TTFT ms | P99 TTFT ms | TPOT ms/tok |
|-----------------|-----------|------------|------------|------------|-------------|-------------|-------------|
| round_robin     |    47.2%  |       48.0 |      230.0 |      232.0 |        18.0 |       200.0 |        0.50 |
| least_loaded    |    47.2%  |       48.0 |      230.0 |      232.0 |        18.0 |       200.0 |        0.50 |
| consistent_hash |    55.6%  |       46.0 |      230.0 |      232.0 |        13.6 |       200.0 |        0.50 |
| prefix_aware    |    86.1%  |       40.9 |       77.0 |       93.5 |         9.2 |        50.0 |        0.50 |

## 3x rate (150.0 req/s target)

| policy          | cache hit | P50 e2e ms | P95 e2e ms | P99 e2e ms | P50 TTFT ms | P99 TTFT ms | TPOT ms/tok |
|-----------------|-----------|------------|------------|------------|-------------|-------------|-------------|
| round_robin     |    47.2%  |       48.0 |      230.0 |      232.0 |        18.0 |       200.0 |        0.50 |
| least_loaded    |    47.2%  |       48.0 |      230.0 |      232.0 |        18.0 |       200.0 |        0.50 |
| consistent_hash |    55.6%  |       46.0 |      230.0 |      232.0 |        13.6 |       200.0 |        0.50 |
| prefix_aware    |    86.1%  |       41.0 |       77.0 |       93.5 |         9.2 |        50.0 |        0.50 |

## 10x rate (500.0 req/s target)

| policy          | cache hit | P50 e2e ms | P95 e2e ms | P99 e2e ms | P50 TTFT ms | P99 TTFT ms | TPOT ms/tok |
|-----------------|-----------|------------|------------|------------|-------------|-------------|-------------|
| round_robin     |    47.2%  |       48.0 |      230.0 |      232.0 |        18.0 |       200.0 |        0.50 |
| least_loaded    |    47.2%  |       48.0 |      230.0 |      232.0 |        18.0 |       200.0 |        0.50 |
| consistent_hash |    55.6%  |       46.0 |      230.0 |      232.0 |        16.0 |       200.0 |        0.50 |
| prefix_aware    |    86.1%  |       62.2 |      103.0 |      104.5 |        25.4 |        64.5 |        0.50 |

