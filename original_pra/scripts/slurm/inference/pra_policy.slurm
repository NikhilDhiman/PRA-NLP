#!/bin/bash
#SBATCH --job-name=pra_policy
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --account=ml4science
#SBATCH --partition=a100_normal_q
#SBATCH --mail-user=timothys21@vt.edu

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

REPO=/home/timothys21/PRA-NLP/original_pra
BRANCH=EDA
ENV="${PRA_CONDA_ENV:-pra}"          # override with: PRA_CONDA_ENV=other sbatch ...

fail() { echo "[ERROR] $*" >&2; exit 2; }

# --- Arguments: resolve the config to an absolute path BEFORE changing directory ---
CONFIG_ARG="${1:?Usage: sbatch pra_policy.slurm <config.yaml> [extra pra-policy flags...]}"
shift
[ -f "$CONFIG_ARG" ] || fail "Config not found: $CONFIG_ARG (looked relative to $(pwd))"
CONFIG_PATH="$(realpath "$CONFIG_ARG")"

# --- Always run from the repo, wherever sbatch was called from ---
cd "$REPO" || fail "Repo not found: $REPO"

# --- Logs: set up first so every check below is recorded ---
: "${PRA_DATA_ROOT:=./data}"
: "${PRA_OUTPUT_ROOT:=./outputs}"
export PRA_DATA_ROOT PRA_OUTPUT_ROOT

CONFIG_NAME="$(basename "$CONFIG_PATH" .yaml)"
LOG_DIR="$PRA_OUTPUT_ROOT/logs/policy/$(date +%Y-%m-%d)/${CONFIG_NAME}_${SLURM_JOB_ID:-local}"
mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/output.log" 2> "$LOG_DIR/error.log"

# --- Check 1: correct branch, no uncommitted edits to tracked files ---
CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
[ "$CURRENT_BRANCH" = "$BRANCH" ] || fail "Repo is on branch '$CURRENT_BRANCH', expected '$BRANCH'"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  git status --short --untracked-files=no >&2
  fail "Uncommitted changes to tracked files in $REPO; commit or stash them first"
fi
COMMIT="$(git rev-parse --short HEAD)"

# --- Activate the environment ---
if [ -n "${PRA_ENV_SCRIPT:-}" ]; then
  # shellcheck disable=SC1090
  source "$PRA_ENV_SCRIPT"
  # arc_env.sh's C++ library workaround, applied to this job.
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  command -v conda >/dev/null || fail "conda not found on PATH (add the cluster's module load line above this)"
  # conda.sh works in batch jobs; ~/.bashrc often exits early in non-interactive shells
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$ENV"
fi

# --- Check 2: correct env, and python comes from it ---
[ "${CONDA_DEFAULT_ENV:-}" = "$ENV" ] || fail "Active conda env is '${CONDA_DEFAULT_ENV:-none}', expected '$ENV'"
PYTHON="$(command -v python)"
case "$PYTHON" in
  "$CONDA_PREFIX"/*) ;;
  *) fail "python resolves to $PYTHON, not inside $CONDA_PREFIX" ;;
esac

# --- Check 3: the pra package is imported from THIS repo (i.e. the EDA branch code) ---
PRA_FILE="$(python -c 'import os, pra; print(os.path.realpath(pra.__file__))')" || fail "Cannot import pra"
case "$PRA_FILE" in
  "$(realpath "$REPO")"/*) ;;
  *) fail "pra is imported from $PRA_FILE, not from $REPO. Fix with: pip install -e $REPO" ;;
esac

# --- Check 4: GPU visible to torch ---
python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' \
  || fail "torch cannot see a GPU on $(hostname)"

echo "============================================"
echo "pra-policy: $CONFIG_NAME"
echo "  Job ID:   ${SLURM_JOB_ID:-local}"
echo "  Node:     $(hostname)"
echo "  Started:  $(date)"
echo "  Branch:   $BRANCH @ $COMMIT"
echo "  Env:      $CONDA_DEFAULT_ENV ($PYTHON)"
echo "  pra from: $PRA_FILE"
echo "  Versions: $(python -c 'import torch, vllm; print(f"torch {torch.__version__}, vllm {vllm.__version__}")')"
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