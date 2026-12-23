#!/bin/bash
# Stand up a pool of vLLM OpenAI-compat workers on Zaratan GPU nodes.
# One task per node, one GPU per task, vLLM on port 8000 of each node.
# Writes pool.toml in the submission directory, then stays alive.
#
# Default: 4 nodes x 1 GPU (A100-40GB or H100), 4 hours wall time.
# Override with: sbatch -A web-infra-rl --time=08:00:00 ...  launch-vllm-pool.sbatch
#
# After allocation, from another shell on the login node:
#     cargo run --release --bin serve -- --pool pool.toml --policy prefix_aware
#     cargo run --release --bin replay_live -- \
#         --input data/sharegpt_sample.json \
#         --url http://localhost:3000 \
#         --tag prefix_aware

#SBATCH --account=i-infra-rl
#SBATCH --job-name=vllm-pool
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/vllm-pool-%j.out
#SBATCH --error=logs/vllm-pool-%j.err

set -euo pipefail

mkdir -p logs

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
VLLM_PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

echo "sbatch job $SLURM_JOB_ID, nodes: $SLURM_JOB_NODELIST"
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "resolved: ${nodes[*]}"

# Write pool.toml at submission dir so the router on the login node can
# pick it up. Hostnames are resolvable within the cluster network.
pool_path="$SLURM_SUBMIT_DIR/pool.toml"
: > "$pool_path"
for i in "${!nodes[@]}"; do
    host="${nodes[$i]}"
    cat >> "$pool_path" <<EOF
[[worker]]
id = "vllm-$i"
url = "http://${host}:${VLLM_PORT}"
max_batch = 32
kv_cache_gb = 40
model = "${MODEL}"

EOF
done
echo "wrote $pool_path:"
cat "$pool_path"

# Module and env setup. Adjust names for whatever Zaratan currently exposes.
module purge
module load python/3.10 cuda/12.1 || true

# Assumes a virtualenv at ~/vllm-env with vLLM already installed.
# One-time setup: python -m venv ~/vllm-env && source ~/vllm-env/bin/activate && pip install vllm
VENV="${VLLM_VENV:-$HOME/vllm-env}"
if [[ -f "$VENV/bin/activate" ]]; then
    source "$VENV/bin/activate"
else
    echo "missing $VENV; create it with python -m venv $VENV && pip install vllm"
    exit 1
fi

# Give the HF cache a predictable location so prefill KV blocks are shared.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"

# Launch one vLLM OpenAI server per task.
srun --kill-on-bad-exit=1 --ntasks-per-node=1 bash -c "
    set -euo pipefail
    echo \"\$(hostname) starting vLLM on port ${VLLM_PORT}\"
    exec python -m vllm.entrypoints.openai.api_server \
        --host 0.0.0.0 \
        --port ${VLLM_PORT} \
        --model ${MODEL} \
        --max-model-len ${MAX_MODEL_LEN} \
        --dtype auto \
        --disable-log-requests
"
