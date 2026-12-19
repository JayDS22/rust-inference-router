# When prefix-aware routing loses to round-robin: a measured finding from a Dynamo port

I ported one subsystem of NVIDIA's [Dynamo](https://github.com/ai-dynamo/dynamo) to Rust: the KV-cache-aware request router that picks which worker in a fleet of vLLM / TGI / SGLang servers gets a new request, based on which worker already has the longest prefix of that request in its KV cache. Then I benchmarked it against three baselines on three workloads. On two of those workloads the smart policy won by 12 to 18 percentage points of cache locality. On the third workload it lost to round-robin. This post is about that third workload and what it means for cross-worker scheduling design.

Repo: [github.com/JayDS22/rust-inference-router](https://github.com/JayDS22/rust-inference-router). All numbers below are reproducible via `make bench-full`.

## The four policies

The harness runs an identical generated request stream through four policies on independent state:

- `round_robin`: picks `workers[i % n]`. Dumb, deterministic.
- `least_loaded`: picks the worker with the lowest pending count, ties by worker id. Classic.
- `consistent_hash`: 64 virtual nodes per worker, hashes the token sequence onto the ring, picks the first worker clockwise. Dynamo's cold-cache fallback.
- `prefix_aware`: the port. Three stages per route: longest-prefix match in a shared radix tree, then consistent-hash if cold, then least-loaded as tiebreaker.

Every policy also carries its own per-worker cache tracker so I can measure cache locality fairly. Two trackers run in parallel on every request:

- `exact hit`: the chosen worker has previously seen THIS exact token sequence.
- `radix hit`: the chosen worker has previously seen ANY sequence that shares the first token with this one (per-worker radix tree).

## Two workloads where prefix-aware wins cleanly

**Zipf(1.1), 100K requests, 10K prefix pool, 8 workers, concurrency 32.** This is the heavy-tail case: a few popular prefixes dominate traffic.

| policy          | exact hit | radix hit |
|-----------------|-----------|-----------|
| round_robin     |    80.05% |    80.05% |
| least_loaded    |    80.08% |    80.08% |
| consistent_hash |    92.61% |    92.61% |
| prefix_aware    |    92.61% |    92.61% |

Prefix-aware beats round-robin by 12.6 points of cache locality on repeated-prefix traffic. Consistent-hash matches it because once a prefix is stable, both policies route to the same worker.

**Chat, 100K requests, 32-token shared system prompt, 10K tail pool.** System-prompt sharing is the standard argument for cross-worker locality.

| policy          | exact hit | radix hit |
|-----------------|-----------|-----------|
| round_robin     |    94.70% |    94.71% |
| least_loaded    |    94.72% |    94.73% |
| consistent_hash |    97.75% |    97.76% |
| prefix_aware    |    97.75% |    97.75% |

Prefix-aware collapses all 100K requests onto one worker (w3 in the run), because they all share the system prompt. That is the correct behavior. The worker keeps the shared prefix hot. Baselines scatter it.

So far, so smart.

## The RAG workload where prefix-aware loses

**RAG, 100K requests, 10-chunk pool, 3 random chunks per request + a unique query token.** Think retrieval-augmented generation where each request stuffs a few retrieved passages and ends with a user query.

| policy          | exact hit | radix hit |
|-----------------|-----------|-----------|
| round_robin     |     0.00% |     6.45% |
| least_loaded    |     0.00% |     6.45% |
| consistent_hash |     0.00% |     6.48% |
| prefix_aware    |     0.00% |     0.81% |

Exact hit is zero everywhere because every request has a unique trailing token. Expected.

Radix hit tells the real story. Round-robin and least-loaded land about 6.45% of requests on a worker that has previously seen some chunk-prefix overlap. Consistent-hash matches them at 6.48%. Prefix-aware scores 0.81%. The smart policy is 8 times worse than the dumb one on this workload.

## Why

Look at the per-worker distribution for prefix-aware on this run:

```
w0: 19731  w4: 20194  w5: 19934  w6: 10076  w7: 30065
(w1, w2, w3: 0)
```

Prefix-aware routed every request to one of five workers and starved the other three. The radix tree is keyed on the first few tokens of the request, which for this workload are the first chunk of the three. There are 10 possible chunks in the pool, so the radix fans out across at most 10 initial-chunk buckets. Those buckets happen to resolve to five distinct workers via the longest-prefix-match descent. Three workers never see traffic because no insert ever landed a radix node that resolves to them.

Now here is the reason the hit rate collapses. The radix tree can tell prefix-aware "this request's first chunk matches something worker w7 has seen." Prefix-aware routes to w7. But the second and third chunks of this request are a different random sample. w7 has seen a lot of (chunk_X, ...) sequences but the specific (chunk_X, chunk_Y, chunk_Z, query_token) sequence this request is composed of is almost always new to w7.

Meanwhile round-robin routes the same request to whichever worker happens to be next in the cursor. If that worker has previously seen chunk_X as its first chunk by accident, we score a radix hit. Across 100K requests and 8 workers, the accidental alignment happens about 6.45% of the time.

The root cause: prefix-aware optimizes for depth of the first-chunk match. On a workload where the FIRST chunk is representative of the full request (zipf, chat), that is exactly right. On a workload where the FIRST chunk is drawn uniformly from a small discrete pool and the rest of the request is independent (RAG), depth of first-chunk match tells you almost nothing about the rest of the sequence. Prefix-aware over-indexes on the one signal that does not generalize.

## What this suggests

A multi-chunk-aware routing variant: hash the first K chunks (or the first K tokens past the first chunk boundary) instead of consuming the longest unary prefix. That gives you a routing key with more entropy than "first chunk" without becoming "the whole sequence" (which collapses to consistent-hash). I haven't built this yet; it's the obvious Phase 2 for RAG-shaped workloads.

One caveat on the metric itself. This is a routing-decision benchmark, not a TTFT measurement. Real KV cache reuse at inference time depends on the worker's prefix cache implementation (SGLang RadixAttention, vLLM PagedAttention) and how it handles the partial overlap I'm measuring here. The radix-hit number at the router level is an upper bound on what the worker could reuse, not a direct TTFT prediction.

## Caveats

- The RAG workload is synthetic: 10 chunks, 3 picked at random, unique trailing token. Real retrieval systems have more chunks, correlated retrieval, and query reuse. The qualitative finding (prefix-aware over-concentrates on first-chunk) generalizes; the specific numbers do not.
- `prefix_aware` here is a port, not production Dynamo. Dynamo's full system also tracks KV block occupancy and handles prefill/decode disaggregation. Those signals could change the ranking on RAG.
- Hit-rate is a locality proxy. End-to-end TTFT requires GPU workers behind the router; that's Phase 2.

## Links

- Code: [rust-inference-router](https://github.com/JayDS22/rust-inference-router)
- The PR that added the radix-hit model: [#2](https://github.com/JayDS22/rust-inference-router/pull/2)
- Full bench harness: [src/bin/loadgen.rs](https://github.com/JayDS22/rust-inference-router/blob/main/src/bin/loadgen.rs)
- Dynamo upstream: [github.com/ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo)
- SGLang RadixAttention paper: [arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)
