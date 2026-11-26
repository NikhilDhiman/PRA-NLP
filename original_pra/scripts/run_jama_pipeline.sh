#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v pra-sample >/dev/null 2>&1 && [[ -x "$PWD/.venv/bin/pra-sample" ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
fi

export PRA_DATA_ROOT="${PRA_DATA_ROOT:-$PWD/data}"
export PRA_OUTPUT_ROOT="${PRA_OUTPUT_ROOT:-$PWD/outputs}"
jama_data="$PRA_DATA_ROOT/jama_challenge"
export PRA_RETRIEVER_INDEX="${PRA_RETRIEVER_INDEX:-$jama_data/index}"
jama_run="$PRA_OUTPUT_ROOT/jama"
export PRA_JAMA_REWARD_MODEL="$jama_run/sft/qwen3_4b_jama/final_model"

stage="${1:-}"
case "$stage" in
  prepare)
    python scripts/prepare_jama.py --download --output-dir "$jama_data"
    ;;
  index)
    python -m pra.data.build_medqa_index --input "$jama_data/train.jsonl" \
      --output-dir "$PRA_RETRIEVER_INDEX" --source jama \
      --model "${JAMA_ARTICLE_ENCODER:-ncbi/MedCPT-Article-Encoder}"
    ;;
  sample|retrieve|label)
    split="${2:?Specify train or dev}"
    if [[ "$split" != train && "$split" != dev ]]; then
      echo "Only train and dev can be used to generate training traces." >&2
      exit 2
    fi
    case "$stage" in
      sample)
        pra-sample --input_jsonl_path "$jama_data/$split.jsonl" \
          --output_path "$jama_run/sampled/$split.json" --samples_per_question 1 \
          --tensor_parallel_size "${JAMA_POLICY_TP:-1}" \
          --max_model_len "${JAMA_POLICY_MAX_MODEL_LEN:-16384}"
        ;;
      retrieve)
        pra-retrieve --input "$jama_run/sampled/$split.json" \
          --output "$jama_run/retrieved/$split.json" --index_path "$PRA_RETRIEVER_INDEX" \
          --sources jama --rerank_topk 8 --workers_per_gpu "${JAMA_RETRIEVAL_WORKERS:-1}"
        ;;
      label)
        teacher_args=()
        if [[ -n "${JAMA_TEACHER_TP:-}" ]]; then
          teacher_args+=(--tensor_parallel_size "$JAMA_TEACHER_TP")
        fi
        pra-label --input "$jama_run/retrieved/$split.json" \
          --output "$jama_run/labeled/$split.json" \
          --teacher_model_path "${JAMA_TEACHER_MODEL:-Qwen/Qwen3-235B-A22B-Instruct-2507}" \
          "${teacher_args[@]}"
        ;;
    esac
    ;;
  pack)
    python scripts/pack_jama_rewards.py --labeled-dir "$jama_run/labeled" \
      --output-dir "$jama_run/rewards"
    ;;
  train)
    torchrun --standalone --nproc_per_node "${JAMA_SFT_GPUS:-1}" \
      -m pra.training.sft --config configs/training/qwen3_4b_jama.yaml
    ;;
  evaluate)
    if [[ ! -f "$PRA_JAMA_REWARD_MODEL/config.json" ]]; then
      echo "Train the JAMA reward model first. Missing $PRA_JAMA_REWARD_MODEL/config.json" >&2
      exit 2
    fi
    gpu_csv="${2:-${CUDA_VISIBLE_DEVICES:-0,1,2}}"
    IFS=, read -ra beam_gpus <<< "$gpu_csv"
    if (( ${#beam_gpus[@]} < 3 )); then
      echo "The JAMA beam config assigns separate GPUs to the policy, retriever, and reward server." >&2
      exit 2
    fi
    bash scripts/local/inference/pra_beam_local.sh configs/inference/beam_qwen3_4b_jama.yaml "$gpu_csv"
    ;;
  *)
    echo "Usage: $0 {prepare|index|sample|retrieve|label|pack|train|evaluate} [split or GPU CSV]" >&2
    exit 2
    ;;
esac
