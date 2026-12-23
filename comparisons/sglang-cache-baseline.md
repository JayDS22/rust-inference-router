# sglang cache-aware router baseline

[sglang](https://github.com/sgl-project/sglang) ships a RadixAttention
cache aware routing layer that is the closest open-source analog to
Dynamo's KV-aware router. It indexes which prompt prefixes each worker
has cached and routes new requests to the worker with the longest match,
falling back to least-loaded on ties or misses.

## Mapping to this repo

`prefix_aware` in `src/policies.rs` and the underlying `Router::route`
pipeline implement the same three-stage decision: longest-prefix match,
consistent-hash ring, least-loaded fallback. This is the published
Dynamo and sglang algorithm.

## How to run sglang's real router against the same input

```bash
# sglang workers already carry RadixAttention internally
python -m sglang.launch_server --model-path meta-llama/Llama-3-8B --port 30000
python -m sglang.launch_server --model-path meta-llama/Llama-3-8B --port 30001
python -m sglang.launch_server --model-path meta-llama/Llama-3-8B --port 30002

# cache-aware router: runs on CPU, same role this crate plays
python -m sglang.srt.openai_api.router \
    --worker-urls http://localhost:30000 http://localhost:30001 http://localhost:30002 \
    --port 8000
```

Then point the ShareGPT replay at the sglang router endpoint. As with
vLLM: when both routers implement the same algorithm, the comparison
reduces to the one in `results/sharegpt-replay.md`.

## Why we don't stand up sglang here

- Each worker needs a GPU; sglang does not meaningfully run on CPU
- Comparing router algorithms at the simulator layer already gives the
  routing signal we want to measure
- Running real sglang would introduce a second variable (worker engine)
  that is orthogonal to the routing question

If you have GPUs available, run sglang's router against the ShareGPT
dataset and append the result to `results/sharegpt-replay.md`. Expected
delta vs this repo's `prefix_aware`: within noise, since both implement
the same algorithm on the same data.
