#!/bin/bash
#SBATCH --job-name=pra_retrieval_fixture
#SBATCH --account=ml4science
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/pra/outputs/logs/retrieval_smoke/retrieval_fixture_%j.log
#SBATCH --error=/scratch/%u/pra/outputs/logs/retrieval_smoke/retrieval_fixture_%j.log

set -euo pipefail

REPO_ROOT="/home/${USER}/Projects/Side_Projects/PRA-NLP/original_pra"
cd "$REPO_ROOT"
source scripts/arc_env.sh

BASE_INDEX_PATH="/scratch/${USER}/pra/faiss_index_smoke"
if [ -d "$BASE_INDEX_PATH" ] && [ -n "$(find "$BASE_INDEX_PATH" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    INDEX_PATH="${BASE_INDEX_PATH}_${SLURM_JOB_ID}"
else
    INDEX_PATH="$BASE_INDEX_PATH"
fi
mkdir -p "$INDEX_PATH"
export PRA_RETRIEVER_INDEX="$INDEX_PATH"

echo "FIXTURE_LABEL MedQA training-question fixture"
echo "JOB_ID $SLURM_JOB_ID"
echo "HOSTNAME $(hostname)"
echo "COMMIT $(git rev-parse HEAD)"
echo "HF_HOME $HF_HOME"
echo "INDEX_PATH $PRA_RETRIEVER_INDEX"
nvidia-smi

# Nikhil's builder has no CLI arguments; it reads PRA_RETRIEVER_INDEX.
pra_python -m pra.data.build_medqa_index

# This imports pra.utils.retriever, the implementation called by pra-beam.
pra_python scripts/local/validate_retrieval_fixture.py \
    --index-path "$PRA_RETRIEVER_INDEX" \
    --device cuda:0

echo "RETRIEVAL_FIXTURE_SMOKE PASSED"
