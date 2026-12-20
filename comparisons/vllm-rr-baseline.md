# vLLM default router baseline

vLLM's default router distributes incoming requests across the pool using
round-robin selection. It does not inspect prompt contents. This is the
cheapest, dumbest baseline and the one every cache-aware router must
beat.

## Mapping to this repo

`round_robin` in `src/policies.rs` implements exactly this policy. On the
same workload and simulator, it produces the comparison baseline the chart
labels as "vLLM default."

## How to run vLLM's real router against the same input

```bash
# three vLLM workers, round-robin at the client
python -m vllm.entrypoints.api_server --port 8000 --model meta-llama/Llama-3-8B
python -m vllm.entrypoints.api_server --port 8001 --model meta-llama/Llama-3-8B
python -m vllm.entrypoints.api_server --port 8002 --model meta-llama/Llama-3-8B

# vLLM does not ship a front-door router; you use a reverse proxy
# (nginx, haproxy, or this repo's serve binary with round_robin policy)
# and point clients at it.
```

Then run the ShareGPT replay against the proxy. In practice this measures
the same algorithm this repo's `round_robin` policy does, so the apples
to apples comparison is already in `results/sharegpt-replay.md`.

## When vLLM round-robin wins

- Short prompts (chat, tool-call turns under 50 tokens)
- Uniform workloads with no shared prefixes
- Strict fairness requirements (regulatory, debuggability)

## When it loses (and prefix-aware wins)

- Any workload with shared system prompts (chat, RAG, agents)
- Any multi-turn traffic where turn N shares a prefix with turns 1..N-1
- High prefill cost regimes (long prompts, batch=1, large models)

The ShareGPT sample is multi-turn with repeated system prompts, so the
expected delta (and the measured delta in `results/sharegpt-replay.md`)
is large: +38.9 pp cache hit rate and ~60% P99 latency reduction.
