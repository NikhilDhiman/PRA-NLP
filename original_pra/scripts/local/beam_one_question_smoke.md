# One-question PRA integration smoke test

This document records the verified ARC smoke run and provides a portable
PandemicDA handoff. The run validates technical integration; it is not a
benchmark result or a reproduction of PRA accuracy.

## Verified ARC result

| Field | Verified value |
| --- | --- |
| Git commit | `ae3fdef2b620b8976519ad1c2a31080521ae4d60` — `Fix policy context and beam smoke reasoning budget` |
| Slurm job | `8626470` |
| State / exit code | `COMPLETED` / `0:0` |
| Node / runtime | `tc-dgx009` / `00:06:08` |
| Allocation | 1 node, 4 CPUs, 64 GiB RAM, 3 A100 GPUs, 30-minute limit |
| Output | `/scratch/suhridd22/pra/outputs/beam_one_question/job_8626470` |
| Fixture index | `/scratch/suhridd22/pra/retrieval_cpu_8545276_uexYgX/index` |
| Policy / context | `Qwen/Qwen3-4B-Instruct-2507` / 4096 tokens |
| Reward | `process-reward-agents/qwen3-4b-pra-reward-v1.0` |
| Retrieval | source `textbooks`; `K_max: 10`; beam width 1; 2 candidates |
| Execution | 8 saved reasoning steps and 32 controller iterations |
| Prediction | parsable answer `A`; gold answer `B` |
| Technical result | **Pass**: the end-to-end process exited 0 and saved a parsable prediction |
| Accuracy result | **Incorrect** on this question; accuracy is reported separately from technical status |

Every round exercised policy generation, retrieval routing, FAISS lookup,
MedCPT reranking, evidence-conditioned reward scoring and beam pruning. The
real run saved `final_prediction.json` plus the controller trace in
`fsm_state_trace.jsonl`. The EngineCore force-kill warning happened during
cleanup after prediction export; Slurm still completed with exit code 0.

The five-record index contains MedQA training questions and answer options.
Its filename/source label is `textbooks`, but it is only a plumbing fixture:
it is not the intended medical evidence corpus, does not establish medically
relevant retrieval and must not be used for benchmark claims.

The job recorded these input hashes:

```text
d4a3a95a59c5a546f127e0081cbb9f6ae0ef48259ae2833a49099e880010d19a  configs/inference/beam_one_question_smoke.yaml
fd2d619eb231ab52a45ef392baa303c53cb3997845e3b9c71695aba7f613c8a1  scripts/slurm/inference/pra_beam_one_question.slurm
79b8e735a7f3f54a6f8e4681bcfa2a3449e1f1d68481ec03ca91cf0ab77df38b  scripts/local/beam_one_question_io.py
```

## What failed before the verified run

| Stage | Symptom | Fix and verification |
| --- | --- | --- |
| First integrated run | vLLM used the policy model's enormous default context and could not allocate its KV cache. | Added validated, optional `policy_max_model_len` forwarding and set this smoke to `4096`. |
| Next integrated run | The real pipeline ran, but `K_max: 1` stopped reasoning after one step and left no parsable answer. | Raised the smoke budget to `K_max: 10`; expanded the offline controller test for multi-round continuation and legacy configs that omit the new option. |
| Job `8626470` | Real models completed eight saved steps and exported answer `A`. | Verified both fixes end to end. The wrong gold comparison (`B`) is an accuracy error, not a pipeline failure. |

## Component status

| Component | Status | Scope |
| --- | --- | --- |
| Policy vLLM initialization at 4096 tokens | Verified on ARC A100 | Real cached policy checkpoint |
| Generation and multi-round controller | Verified | 8 saved steps, 32 controller iterations |
| Retrieval routing, FAISS and MedCPT reranking | Verified | Five-record plumbing fixture only |
| Evidence-conditioned reward server | Verified | Real reward checkpoint |
| Beam expansion and pruning | Verified | Width 1 from 2 candidates |
| Prediction and trace export | Verified | Non-null answer and saved trace |
| Benchmark accuracy | Not established | One answer was incorrect; fixture is not a medical corpus |
| PandemicDA/L40 compatibility | Not yet verified | Three L40s are plausible for this 4B/4096-token smoke, but must be tested |

## PandemicDA setup and validation

Use PandemicDA-specific storage, modules and scheduler settings. Do not copy
Suhrid's ARC paths or assume ARC's `CUDA/13.0.2` module, `CUDA_HOME`,
`ml4science` account, `a100_normal_q` partition, or Conda
`LD_LIBRARY_PATH` workaround exists there.

1. **Clone and pin the verified code.**

   ```bash
   git clone git@github.com:NikhilDhiman/PRA-NLP.git
   cd PRA-NLP
   git checkout test_branch
   git rev-parse HEAD
   git log -1 --oneline
   git merge-base --is-ancestor ae3fdef HEAD
   ```

   Require commit `ae3fdef2b620b8976519ad1c2a31080521ae4d60` (or a descendant
   that has been reviewed for this workflow) before continuing.

2. **Inventory the host, GPUs and scheduler.** Run these on the intended
   compute host or allocation, not merely a login node:

   ```bash
   hostname
   nvidia-smi
   command -v sbatch || true
   command -v module || true
   module list 2>&1 || true
   ```

   Record the PandemicDA GPU model, driver, scheduler, module names and the
   placeholders `<PANDEMICDA_ACCOUNT>`, `<PANDEMICDA_PARTITION>` and
   `<PANDEMICDA_CUDA_MODULE>` if applicable.

3. **Create the repository environment.** `environment.yml` specifies Python
   3.12; `pyproject.toml` holds the package/dependency constraints. Use a
   repository-specific environment and install the checkout editable:

   ```bash
   cd original_pra
   conda env create -f environment.yml
   conda activate pra_env
   python -m pip install -e ".[training]"
   python -m pip check
   python - <<'PY'
   import sys
   import faiss, huggingface_hub, torch, transformers, vllm
   print("python", sys.version)
   print("torch", torch.__version__, "torch CUDA", torch.version.cuda)
   print("vllm", vllm.__version__)
   print("transformers", transformers.__version__)
   print("faiss", faiss.__version__)
   print("huggingface_hub", huggingface_hub.__version__)
   print("CUDA available", torch.cuda.is_available())
   print("GPU count", torch.cuda.device_count())
   PY
   ```

   If an existing `pra_env` belongs to another checkout, create a distinct
   environment name and activate that instead. Do not install into system
   Python.

4. **Select and verify CUDA.** If PandemicDA uses environment modules, replace
   the placeholder with the installed toolkit selected by its administrators:

   ```bash
   module avail CUDA 2>&1 || true
   module load <PANDEMICDA_CUDA_MODULE>
   command -v nvcc || true
   nvcc --version || true
   python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
   nvidia-smi
   ```

   The driver must support the CUDA runtime shipped with the installed
   PyTorch build; an optional local `nvcc` toolkit need not have the identical
   version string. Set `CUDA_HOME` only to the toolkit actually installed on
   PandemicDA. Apply `env LD_LIBRARY_PATH="$CONDA_PREFIX/lib" ...` only if the
   same `CXXABI`/shared-library import failure seen on ARC appears; otherwise
   leave the loader path alone.

5. **Choose portable storage roots.** Replace every angle-bracket value with a
   real, writable PandemicDA location with sufficient quota:

   ```bash
   export PRA_REPO_ROOT="<PANDEMICDA_REPO_ROOT>/PRA-NLP/original_pra"
   export HF_HOME="<PANDEMICDA_FAST_STORAGE>/hf_cache"
   export HF_HUB_CACHE="$HF_HOME/hub"
   export PRA_OUTPUT_ROOT="<PANDEMICDA_FAST_STORAGE>/pra/outputs"
   export PRA_DATA_ROOT="$PRA_REPO_ROOT/data"
   export PRA_RETRIEVER_ROOT="<PANDEMICDA_FAST_STORAGE>/pra/retriever_indexes"
   mkdir -p "$HF_HOME" "$PRA_OUTPUT_ROOT" "$PRA_RETRIEVER_ROOT"
   cd "$PRA_REPO_ROOT"
   export PYTHONPATH="$PRA_REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
   ```

   Do not put caches, indexes, logs or model weights in Git.

6. **Populate or verify the model cache.** The one-question workflow needs:

   - `Qwen/Qwen3-4B-Instruct-2507`
   - `process-reward-agents/qwen3-4b-pra-reward-v1.0`
   - `ncbi/MedCPT-Query-Encoder`
   - `ncbi/MedCPT-Cross-Encoder`
   - `ncbi/MedCPT-Article-Encoder` when rebuilding an index

   Downloads require network access and storage approval. After they are
   staged, verify local availability without network access:

   ```bash
   HF_HUB_OFFLINE=1 python - <<'PY'
   from huggingface_hub import snapshot_download
   models = [
       "Qwen/Qwen3-4B-Instruct-2507",
       "process-reward-agents/qwen3-4b-pra-reward-v1.0",
       "ncbi/MedCPT-Query-Encoder",
       "ncbi/MedCPT-Cross-Encoder",
       "ncbi/MedCPT-Article-Encoder",
   ]
   for model in models:
       print(model, snapshot_download(model, local_files_only=True))
   PY
   ```

7. **Rebuild the five-record fixture locally.** Never reference Suhrid's ARC
   scratch index. The builder reads `data/medqa_4/train.jsonl` relative to its
   working directory and writes to `PRA_RETRIEVER_INDEX`, so stage exactly five
   records in a disposable work directory:

   ```bash
   export PRA_FIXTURE_WORK="<PANDEMICDA_FAST_STORAGE>/pra/fixture_five"
   export PRA_RETRIEVER_INDEX="$PRA_RETRIEVER_ROOT/medqa_five_fixture"
   mkdir -p "$PRA_FIXTURE_WORK/data/medqa_4" "$PRA_RETRIEVER_INDEX"
   head -n 5 "$PRA_REPO_ROOT/data/medqa_4/train.jsonl" \
     > "$PRA_FIXTURE_WORK/data/medqa_4/train.jsonl"
   cd "$PRA_FIXTURE_WORK"
   PYTHONPATH="$PRA_REPO_ROOT/src" python -m pra.data.build_medqa_index
   PRA_RETRIEVER_INDEX="$PRA_RETRIEVER_INDEX" python - <<'PY'
   import json, os
   import faiss
   root = os.environ["PRA_RETRIEVER_INDEX"]
   index = faiss.read_index(os.path.join(root, "textbooks.index"))
   with open(os.path.join(root, "textbooks_texts.json")) as handle:
       metadata = json.load(handle)
   assert index.ntotal == len(metadata) == 5
   print("EXACT_FIVE_VECTORS_AND_METADATA PASSED")
   PY
   PYTHONPATH="$PRA_REPO_ROOT/src" python \
     "$PRA_REPO_ROOT/scripts/local/validate_retrieval_fixture.py" \
     --index-path "$PRA_RETRIEVER_INDEX" --device cuda:0
   ```

   Require five vectors and five aligned metadata rows in addition to the
   validator's dimension-768, inner-product, metadata-alignment and live
   retrieval checks. The validator writes
   `inference_retrieval_result.json`, which the one-question preflight requires.

8. **Use three GPUs for the smoke.** Expose PandemicDA L40 GPU 0 to the policy,
   GPU 1 to the query encoder/reranker and GPU 2 to the reward server; leave the
   fourth L40 available. Three L40s are a plausible target for these 4B models
   at a 4096-token context, but compatibility and peak memory must be measured
   with the one-question run rather than assumed.

9. **Adapt the execution path to the scheduler.** If PandemicDA uses Slurm,
   start from `scripts/slurm/inference/pra_beam_one_question.slurm` and replace
   its account, partition/GPU request, CUDA/module setup, memory request,
   repository/scratch paths and log location with the inventoried PandemicDA
   values. Preserve the three-GPU mapping, 4096-token limits, preflight,
   readiness check, prediction export and cleanup. Do not submit until the
   adapted launcher has been reviewed.

   If PandemicDA does not use Slurm, the existing launcher is
   `scripts/local/inference/pra_beam_local.sh`. Prepare its one-question config,
   run on an allocated four-L40 host while exposing only GPUs 0–2, then export
   the prediction:

   ```bash
   cd "$PRA_REPO_ROOT"
   export PRA_SMOKE_FIXTURE="$PRA_RETRIEVER_INDEX"
   export PRA_SMOKE_OUTPUT="$PRA_OUTPUT_ROOT/beam_one_question/manual_$(date +%Y%m%d_%H%M%S)"
   python scripts/local/beam_one_question_io.py prepare \
     --fixture "$PRA_SMOKE_FIXTURE" --output "$PRA_SMOKE_OUTPUT" \
     --config configs/inference/beam_one_question_smoke.yaml
   CUDA_VISIBLE_DEVICES=0,1,2 \
     scripts/local/inference/pra_beam_local.sh "$PRA_SMOKE_OUTPUT/config.yaml" 0,1,2
   python scripts/local/beam_one_question_io.py prediction \
     --output "$PRA_SMOKE_OUTPUT"
   ```

   The current smoke YAML includes reward-server settings that are retained
   in newly prepared configs, regardless of config name. For a previously
   prepared config that lacks `reward_server_*` fields, explicitly export
   `PRA_REWARD_DTYPE=bfloat16`, `PRA_REWARD_MAX_MODEL_LEN=4096`, and
   `PRA_REWARD_GPU_MEMORY_UTILIZATION=0.5` before launching; do not edit old
   run artifacts. Environment variables override the YAML values.

   The local launcher assigns its first two GPU IDs to the client and its
   third to the reward server. Review its cleanup and readiness behavior before
   treating it as exact parity with the Slurm launcher.

10. **Validate in increasing scope.** Stop at the first failure:

    1. Imports and CUDA visibility using step 3.
    2. Offline controller: `PYTHONDONTWRITEBYTECODE=1 python scripts/local/test_beam_one_question_offline.py`.
    3. Five-record fixture build and structural validation using step 7.
    4. Policy standalone: `python scripts/local/policy_smoke.py`.
    5. Reward-server smoke: start the vLLM reward server as in the one-question launcher, then run `python scripts/local/reward_smoke.py --case both --max-tokens 5`.
    6. Inference-retriever smoke: rerun `validate_retrieval_fixture.py` against the fixture on GPU 1.
    7. One-question end-to-end smoke using step 9.
    8. Inspect `$PRA_SMOKE_OUTPUT/final_prediction.json` and its referenced `fsm_state_trace.jsonl`.

11. **Apply technical pass criteria.** Require process exit 0, a non-null
    parsable answer, real trace events for generation/search/reward/beam
    expansion and pruning, and a saved prediction. Report answer accuracy
    separately. Passing these criteria with the five-record fixture validates
    plumbing only, not benchmark quality.

12. **Proceed to research evaluation only after integration passes.**

    1. Obtain or build the intended `cpg`, `recop`, `textbooks` and
       `statpearls` evidence indexes.
    2. Validate vector dimension, distance metric, vector/metadata alignment
       and sampled retrieval quality for every source.
    3. Rerun the one-question integration against the real evidence corpus.
    4. Run a fixed 26-question pilot and record its exact commit, config, seed,
       dataset/index versions, scheduler job ID and W&B run where applicable.
    5. Record accuracy, no-answer rate, reasoning steps, retrieval calls, reward
       values, runtime and peak GPU memory.
    6. Reproduce direct, CoT, self-consistency, RAG and PRA baselines before
       evaluating the proposed scoring modifications.

Only these real-corpus, protocol-controlled runs can support benchmark or
research claims.
