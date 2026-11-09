#!/bin/bash
#SBATCH --job-name=pra_retrieval_cpu
#SBATCH --account=ml4science
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/pra/outputs/logs/retrieval_smoke/retrieval_cpu_%j.log
#SBATCH --error=/scratch/%u/pra/outputs/logs/retrieval_smoke/retrieval_cpu_%j.log

set -euo pipefail
STAGE=allocation
trap 'rc=$?; echo "CPU_SMOKE_FAILED stage=$STAGE exit=$rc line=$LINENO" >&2; exit "$rc"' ERR
NODE="$(hostname)"
[[ -n "${SLURM_JOB_ID:-}" && "$NODE" != tinkercliffs* ]]
echo "JOB_ID $SLURM_JOB_ID HOSTNAME $NODE"

STAGE=environment
REPO_ROOT="/home/${USER}/Projects/Side_Projects/PRA-NLP/original_pra"
# arc_env.sh unconditionally loads CUDA. CPU jobs only need its Conda setup,
# existing cache location and tested C++ library workaround.
source /apps/common/software/Miniconda3/24.7.1-0/etc/profile.d/conda.sh
conda activate "/home/${USER}/.conda/envs/pra_env"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="/scratch/$USER/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python - <<'PY'
import sys
import faiss
import torch
import transformers
assert not torch.cuda.is_available(), "CPU smoke must not use a GPU"
print("CPU_ENV_SETUP PASSED", sys.executable, "torch", torch.__version__,
      "transformers", transformers.__version__, "faiss", faiss.__version__)
PY

STAGE=input_preparation
WORK="$(mktemp -d "/scratch/$USER/pra/retrieval_cpu_${SLURM_JOB_ID}_XXXXXX")"
export PRA_RETRIEVER_INDEX="$WORK/index"
echo "WORK_DIR $WORK"
echo "INDEX_PATH $PRA_RETRIEVER_INDEX"
echo "HF_HOME $HF_HOME"
echo "COMMIT $(git -C "$REPO_ROOT" rev-parse HEAD)"
mkdir -p "$WORK/data/medqa_4"
head -n 5 "$REPO_ROOT/data/medqa_4/train.jsonl" > "$WORK/data/medqa_4/train.jsonl"
cp "$REPO_ROOT/scripts/slurm/data/retrieval_fixture_cpu_smoke.slurm" "$WORK/launcher.slurm"
sha256sum "$REPO_ROOT/src/pra/data/build_medqa_index.py" \
    "$REPO_ROOT/src/pra/utils/retriever.py" \
    "$REPO_ROOT/scripts/local/validate_retrieval_fixture.py" \
    "$WORK/launcher.slurm" "$WORK/data/medqa_4/train.jsonl"
cd "$WORK"
python - <<'PY'
import ast
import json
from pathlib import Path
import importlib.util
spec = importlib.util.find_spec("pra.data.build_medqa_index")
tree = ast.parse(Path(spec.origin).read_text())
input_path = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "INPUT"
                          for target in node.targets))
rows = [json.loads(line) for line in Path(input_path).read_text().splitlines()]
assert len(rows) == 5, len(rows)
print("BUILDER_MODULE", spec.origin)
print("BUILDER_INPUT", Path(input_path).resolve(), "RECORDS", len(rows))
PY

STAGE=index_building
# No retry loop: errors (including downloads) are preserved in the Slurm log.
python -m pra.data.build_medqa_index

STAGE=five_record_validation
python - <<'PY'
import json
import os
from pathlib import Path
import faiss
index_path = Path(os.environ["PRA_RETRIEVER_INDEX"])
index = faiss.read_index(str(index_path / "textbooks.index"))
metadata = json.loads((index_path / "textbooks_texts.json").read_text())
rows = [json.loads(line) for line in Path("data/medqa_4/train.jsonl").read_text().splitlines()]
assert index.ntotal == len(metadata) == len(rows) == 5
for i, (row, item) in enumerate(zip(rows, metadata)):
    options = "\n".join(f"{key}: {value}" for key, value in row.get("options", {}).items())
    expected = row["question"] + ("\n" + options if options else "")
    assert item["text"] == expected, f"metadata text mismatch at {i}"
    assert item["source"] == f"medqa_4/train.jsonl:{i}"
print("EXACT_FIVE_VECTORS_AND_INPUT_METADATA PASSED")
PY

STAGE=validator_and_inference_retrieval
python "$REPO_ROOT/scripts/local/validate_retrieval_fixture.py" \
    --index-path "$PRA_RETRIEVER_INDEX" --device cpu

STAGE=result_validation
python - <<'PY'
import json
import os
from pathlib import Path
path = Path(os.environ["PRA_RETRIEVER_INDEX"]) / "inference_retrieval_result.json"
assert path.is_file() and path.stat().st_size > 0
result = json.loads(path.read_text())
assert result["source"] == "textbooks"
assert result["topk"] == 5 and result["rerank_topk"] == 2
texts = result["retrieved_text"]
assert len(texts) == 2 and all(isinstance(text, str) and text.strip() for text in texts)
print("RESULT_PATH", path)
PY
echo 'RETRIEVAL_FIXTURE_CPU_SMOKE PASSED'
