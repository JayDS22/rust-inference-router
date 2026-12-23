# Zaratan runbook: real-GPU ShareGPT replay

Replaces the simulator in `src/simulator.rs` with actual vLLM workers on
UMD Zaratan GPU nodes. Produces real wall-clock TTFT, TPOT, and P99 e2e
numbers per policy, the direct counterpart to `results/sharegpt-replay.md`.

Target accounts (pick the one with available allocation when you submit):
`i-infra-rl` or `web-infra-rl`.

## One-time setup on Zaratan

```bash
ssh <netid>@login.zaratan.umd.edu
cd /scratch/zt1/project/<group>/rust-inference-router    # or wherever you cloned

# Build the router once (CPU-only, login node is fine).
module load rust/1.82 || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
cargo build --release --bin serve --bin replay_live

# Create a vLLM venv once. ~5-10 min; pulls CUDA wheels.
module load python/3.10 cuda/12.1
python -m venv ~/vllm-env
source ~/vllm-env/bin/activate
pip install vllm

# If the model is gated, log into Hugging Face once.
huggingface-cli login
```

## Per-run workflow

1. Submit the vLLM pool (default: 4 nodes x 1 GPU, 4h wall time):

   ```bash
   mkdir -p logs
   sbatch comparisons/zaratan/launch-vllm-pool.sbatch
   # or with the other account:
   sbatch -A web-infra-rl comparisons/zaratan/launch-vllm-pool.sbatch
   ```

2. Wait for the job to reach `R` (running). The sbatch writes `pool.toml`
   in the submission directory as soon as it starts, with resolved
   compute-node hostnames.

   ```bash
   squeue -u $USER
   watch -n 5 'tail -n 20 logs/vllm-pool-*.out'
   # look for "Uvicorn running on http://0.0.0.0:8000" from each worker
   ```

3. From the login node (or a separate sbatch), start the router. The
   workers' hostnames are reachable from the login node on Zaratan's
   internal fabric.

   ```bash
   ./target/release/serve --pool pool.toml --policy prefix_aware --bind 0.0.0.0:3000 &
   # sanity:
   curl -s http://localhost:3000/health
   ```

4. Run the live replay against the committed sample (fast, ~1 min):

   ```bash
   ./target/release/replay_live \
       --input data/sharegpt_sample.json \
       --url http://localhost:3000 \
       --rate 20 \
       --concurrency 32 \
       --tag prefix_aware
   # writes results/sharegpt-replay-live-prefix_aware.{md,json}
   ```

5. Repeat with each baseline policy. Kill the router and restart with a
   different `--policy`:

   ```bash
   pkill -f target/release/serve
   ./target/release/serve --pool pool.toml --policy round_robin --bind 0.0.0.0:3000 &
   ./target/release/replay_live \
       --input data/sharegpt_sample.json \
       --url http://localhost:3000 \
       --tag round_robin
   ```

6. Optional: real ShareGPT v3 instead of the committed sample. One-time
   download (~200 MB) then re-run step 4-5 with
   `--input data/sharegpt_v3.json`:

   ```bash
   tools/download_sharegpt.sh
   ```

7. Commit the generated `results/sharegpt-replay-live-*.md,json` and push
   to a branch (do not force-push). The markdown is the real-GPU variant
   of the simulated headline table.

## Expected outputs

Each policy run writes one pair of files:

- `results/sharegpt-replay-live-prefix_aware.md` + `.json`
- `results/sharegpt-replay-live-round_robin.md` + `.json`
- `results/sharegpt-replay-live-least_loaded.md` + `.json`
- `results/sharegpt-replay-live-consistent_hash.md` + `.json`

Each markdown has one block with P50/P95/P99 of e2e, TTFT, TPOT, plus
the router-reported cache hit rate from the `x-router-prefix-cache-hit`
response headers. Compare side by side against
`results/sharegpt-replay.md` (simulated) to confirm the simulator's
predictions.

## Cleanup

```bash
scancel <job-id>
pkill -f target/release/serve
```

## Troubleshooting

- **"CUDA out of memory" on model load**: lower `--max-model-len` in the
  sbatch env (`MAX_MODEL_LEN=2048 sbatch ...`) or pick a smaller model
  (`MODEL=Qwen/Qwen2.5-3B-Instruct sbatch ...`).
- **"address already in use" on the router**: another serve binary is
  still running; `pkill -f target/release/serve`.
- **"worker unreachable" in router logs**: the compute nodes may not be
  routable from your login shell; run the router inside the allocation
  via a second sbatch rather than on the login node. Easiest: add a
  `rust-inference-router/target/release/serve --pool pool.toml ... &`
  line at the end of the launch script, before the `srun`.
- **Hugging Face gated model**: either accept the license on the HF web
  UI then `huggingface-cli login`, or pick an ungated model
  (`MODEL=Qwen/Qwen2.5-7B-Instruct sbatch ...`).

## What this replaces

- `results/sharegpt-replay.md` (simulated, no GPUs): predictions from
  `src/simulator.rs` calibrated to published numbers.
- `results/sharegpt-replay-live-*.md` (real GPUs): the same workload,
  same policies, actual wall-clock prefill + decode.

The chart script in `results/sharegpt_chart.py` reads the simulated JSON
by default; after a Zaratan run you can point it at the live JSON by
setting `DATA = HERE / "sharegpt-replay-live-prefix_aware.json"` or
teaching it to overlay both.
