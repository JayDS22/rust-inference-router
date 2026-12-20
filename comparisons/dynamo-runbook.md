# NVIDIA Dynamo as a baseline (non-runnable on commodity hardware)

NVIDIA's [Dynamo](https://github.com/ai-dynamo/dynamo) is the reference
KV-aware scheduler this project ports a subsystem of. Running Dynamo end
to end as a baseline for the ShareGPT replay requires:

1. **DGX-class hardware.** The reference serving deployment assumes 8x H100
   or 8x A100 GPUs per worker. Dynamo itself can be built on smaller
   hardware, but the KV-aware routing signal it demonstrates only shows up
   under the batched prefill regime that modern GPUs deliver.
2. **NIXL + GPUDirect RDMA.** The disaggregated prefill/decode transport
   leans on GPUDirect; without it the comparison measures the transport
   fallback rather than the routing algorithm.
3. **TensorRT-LLM worker engines.** Dynamo's default workers are TRT-LLM;
   substituting vLLM is possible but introduces a second independent
   variable.
4. **Kubernetes + etcd + NATS.** The scheduler is distributed by design
   and the control plane does not run in-process.

None of these are available on this project's CI or on a developer laptop,
so we substitute at the scheduler level: the `prefix_aware` policy in this
repo implements the same longest-prefix-match + consistent-hash fallback
Dynamo describes, and is compared against the same workload under the
same simulator so the routing signal is isolated.

## What a real-hardware run would look like

```bash
# on an 8x H100 node with 400GbE + NVLink Switch
git clone https://github.com/ai-dynamo/dynamo && cd dynamo
# follow their quickstart: bring up etcd, NATS, 2 prefill workers, 2
# decode workers, and the KV router on ports 8000 + 8001 + 50051
kubectl apply -f deploy/k8s/overlays/sharegpt-replay/

# then point this project's bench at the Dynamo OpenAI endpoint and
# the matching pool.toml:
cargo run --release --bin sharegpt_replay -- \
    --input data/sharegpt_v3.json \
    --out-dir results/dynamo
```

Side-by-side numbers would then appear in `results/dynamo/` and the
`results/sharegpt-chart.py` script would add Dynamo as a 5th series.

## What we do instead

- `prefix_aware` (this repo) implements the published Dynamo routing
  algorithm. It runs on commodity hardware because routing is CPU-only.
- The worker-side engine effect (PagedAttention, TRT-LLM graphs) is
  deliberately held constant across policies by the simulator so the
  comparison isolates the routing decision, not the engine.
- The ShareGPT replay in `results/sharegpt-replay.md` therefore measures
  "what the Dynamo KV-aware policy would give you at the scheduler layer
  on this workload," which is the question most readers actually care
  about.

If you later run the real Dynamo on real GPUs, append the numbers to
`results/sharegpt-replay.md` as a new column and add a series to the
chart script. The harness takes `--out-dir` so running both does not
overwrite.
