# Comparison baselines

Phase 2's thrust C asks for a comparison against at least one real router
baseline. The canonical target is NVIDIA Dynamo's KV-aware router. Dynamo
runs on DGX-class hardware and does not stand up on a laptop, so this
directory documents the substitution we chose and makes the mapping to
published production routers explicit.

## What's compared

| production router         | closest policy in this repo |
|---------------------------|------------------------------|
| vLLM default (round-robin)| `round_robin`                |
| vLLM `--load-balance`     | `least_loaded`               |
| generic consistent hash   | `consistent_hash`            |
| sglang RadixAttention     | `prefix_aware`               |
| NVIDIA Dynamo KV-aware    | `prefix_aware`               |

The four policies share the same workload, pool, simulator, and seed, so
the comparison is apples to apples at the scheduler level. What they do
NOT share is the worker-side engine: a real vLLM worker benefits from
PagedAttention regardless of router; a real sglang worker benefits from
RadixAttention regardless of router. The routing-layer signal is isolated
in our simulator by keeping the worker model constant across policies.

## Headline

See `results/sharegpt-chart.png` for the P99-vs-cache-hit plot. Numbers
come from `cargo run --release --bin sharegpt_replay -- --input
data/sharegpt_sample.json` and are reproduced in
`results/sharegpt-replay.md`.

## Files

- `dynamo-runbook.md`      why Dynamo is non-runnable on commodity hardware
                           and what it would take to add it as a baseline
                           against real GPUs
- `vllm-rr-baseline.md`    deploying vLLM's default round-robin router,
                           and how it maps to `round_robin` in this repo
- `sglang-cache-baseline.md`
                           deploying sglang's cache-aware router, and how
                           it maps to `prefix_aware` in this repo
