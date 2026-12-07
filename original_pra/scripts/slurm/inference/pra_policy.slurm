#!/bin/bash
#SBATCH --job-name=pra_policy
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
# Adjust --partition / --gres GPU type / --account for your cluster.

# ============================================================================
# Policy-only inference: the policy answers each question unaided
# (no reward model, no retriever), so a single GPU is enough.
#
# Usage:
#   sbatch scripts/slurm/inference/pra_policy.slurm <config_path> [extra pra-policy flags...]
#
#   e.g. smoke test on 5 questions per dataset:
#   sbatch scripts/slurm/inference/pra_policy.slurm configs/inference/policy_only_qwen3_4b.yaml --limit 5
#
# Env (all optional):
#   PRA_DATA_ROOT, PRA_OUTPUT_ROOT  - expanded inside the config (defaults: ./data, ./outputs)
#   PRA_CONDA_ENV                   - conda env (default: pra_env)
#   PRA_ENV_SCRIPT                  - if set, sourced instead of ~/.bashrc + conda activate
#                                     (e.g. scripts/arc_env.sh on ARC)
# ============================================================================

set -eo pipefail

CONFIG_PATH="${1:?Usage: sbatch pra_policy.slurm <config.yaml> [extra pra-policy flags...]}"
shift
if [ ! -f "$CONFIG_PATH" ]; then
  echo "[ERROR] Config not found: $CONFIG_PATH" >&2
  exit 2
fi

if [ -n "${PRA_ENV_SCRIPT:-}" ]; then
  # shellcheck disable=SC1090
  source "$PRA_ENV_SCRIPT"
  # arc_env.sh's C++ library workaround, applied to this job.
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  source "${HOME}/.bashrc"
  conda activate "${PRA_CONDA_ENV:-pra_env}"
fi

: "${PRA_DATA_ROOT:=./data}"
: "${PRA_OUTPUT_ROOT:=./outputs}"
export PRA_DATA_ROOT PRA_OUTPUT_ROOT

CONFIG_NAME="$(basename "$CONFIG_PATH" .yaml)"
LOG_DIR="$PRA_OUTPUT_ROOT/logs/policy/$(date +%Y-%m-%d)/${CONFIG_NAME}_${SLURM_JOB_ID:-local}"
mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/output.log" 2> "$LOG_DIR/error.log"

echo "============================================"
echo "pra-policy: $CONFIG_NAME"
echo "  Job ID:   ${SLURM_JOB_ID:-local}"
echo "  Node:     $(hostname)"
echo "  Started:  $(date)"
echo "  Config:   $CONFIG_PATH"
echo "  Extra:    $*"
echo "  Logs:     $LOG_DIR"
echo "============================================"
nvidia-smi

set +e
python -u -m pra.inference.policy_only --config "$CONFIG_PATH" "$@"
EXIT_CODE=$?
set -e

echo "============================================"
echo "Job completed at $(date), exit code: $EXIT_CODE"
echo "============================================"
exit "$EXIT_CODE"
