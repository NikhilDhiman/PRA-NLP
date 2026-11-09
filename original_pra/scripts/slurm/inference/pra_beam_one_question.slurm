#!/bin/bash
#SBATCH --job-name=pra_beam_one_question
#SBATCH --account=ml4science
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:3
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/pra/outputs/logs/retrieval_smoke/beam_one_question_%j.log
#SBATCH --error=/scratch/%u/pra/outputs/logs/retrieval_smoke/beam_one_question_%j.log

set -euo pipefail
FIXTURE="${1:?Usage: sbatch pra_beam_one_question.slurm /absolute/validated/fixture}"
for name in textbooks.index textbooks_texts.json inference_retrieval_result.json; do
    if [[ ! -s "$FIXTURE/$name" ]]; then
        echo "[ERROR] Missing or empty fixture file: $FIXTURE/$name" >&2
        exit 2
    fi
done
FIXTURE="$(realpath "$FIXTURE")"
NODE="$(hostname)"
if [[ -z "${SLURM_JOB_ID:-}" || "$NODE" == tinkercliffs* ]]; then
    echo '[ERROR] Requires a compute node with an active Slurm allocation.' >&2
    exit 3
fi
# Slurm executes a spooled copy, so BASH_SOURCE cannot locate the checkout.
REPO_ROOT="${PRA_SMOKE_REPO_ROOT:-/home/${USER}/Projects/Side_Projects/PRA-NLP/original_pra}"
cd "$REPO_ROOT"
source scripts/arc_env.sh
# Force imports from this checkout, even if pra_env has an editable install elsewhere.
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PRA_SMOKE_OUTPUT="/scratch/$USER/pra/outputs/beam_one_question/job_${SLURM_JOB_ID}"
pra_python scripts/local/beam_one_question_io.py prepare \
    --fixture "$FIXTURE" --output "$PRA_SMOKE_OUTPUT" \
    --config configs/inference/beam_one_question_smoke.yaml
exec > >(tee "$PRA_SMOKE_OUTPUT/launcher.log") 2>&1
echo "JOB_ID $SLURM_JOB_ID HOSTNAME $NODE COMMIT $(git rev-parse HEAD)"
echo "OUTPUT $PRA_SMOKE_OUTPUT FIXTURE $FIXTURE"
git status --short
sha256sum configs/inference/beam_one_question_smoke.yaml \
    scripts/slurm/inference/pra_beam_one_question.slurm \
    scripts/local/beam_one_question_io.py "$PRA_SMOKE_OUTPUT/question.jsonl"

IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?Slurm must expose three GPUs}"
if [[ "${#GPUS[@]}" != 3 ]]; then
    echo '[ERROR] Exactly three allocated GPUs required.' >&2
    exit 3
fi
PORT="${VLLM_PORT:-$((8400 + SLURM_JOB_ID % 1000))}"
URL="http://127.0.0.1:$PORT"
SERVER_PID=''
cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        # setsid gives the server and its workers a separate process group.
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
        for ((i=0; i<10; i++)); do
            kill -0 -- "-$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Both processes inherit CUDA/13.0.2 and use precisely the tested Conda lib path.
env CUDA_VISIBLE_DEVICES="${GPUS[2]}" LD_LIBRARY_PATH="$CONDA_PREFIX/lib" \
    setsid python -m vllm.entrypoints.openai.api_server \
    --model process-reward-agents/qwen3-4b-pra-reward-v1.0 \
    --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 1 \
    --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.5 \
    --enforce-eager > "$PRA_SMOKE_OUTPUT/reward_server.log" 2>&1 &
SERVER_PID=$!
READY=0
for ((attempt=0; attempt<180; attempt++)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo '[ERROR] Reward server exited before readiness.' >&2
        exit 4
    fi
    if curl --max-time 2 -fs "$URL/health" > /dev/null; then
        READY=1
        break
    fi
    sleep 2
done
if [[ "$READY" != 1 ]]; then
    echo '[ERROR] Reward server readiness timed out.' >&2
    exit 4
fi
env CUDA_VISIBLE_DEVICES="${GPUS[0]},${GPUS[1]}" LD_LIBRARY_PATH="$CONDA_PREFIX/lib" \
    python -m pra.inference.beam --config "$PRA_SMOKE_OUTPUT/config.yaml" \
    --reward_model_url "$URL/v1/completions"
pra_python scripts/local/beam_one_question_io.py prediction --output "$PRA_SMOKE_OUTPUT"
echo "PREDICTION $PRA_SMOKE_OUTPUT/final_prediction.json"
