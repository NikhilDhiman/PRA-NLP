<p align="center">
  <img src="media/pra-logo.png" alt="Process Reward Agents" width="910">
</p>

# Process Reward Agents for Steering Knowledge-Intensive Reasoning

<p align="center">
  <a href="https://icml.cc/Conferences/2026" target="_blank"><img src="https://img.shields.io/badge/ICML-2026-blueviolet"></a>
  <a href="https://arxiv.org/abs/2604.09482" target="_blank"><img src="https://img.shields.io/badge/arXiv-2604.09482-red"></a>
  <a href="https://process-reward-agents.github.io/" target="_blank"><img src="https://img.shields.io/badge/Project-Page-blue"></a>
  <a href="https://huggingface.co/process-reward-agents/qwen3-4b-pra-reward-v1.0" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20-Model-orange"></a>
  <a href="https://huggingface.co/process-reward-agents" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20-Dataset-orange"></a>
  <a href="https://github.com/eth-medical-ai-lab/pra" target="_blank"><img src="https://img.shields.io/badge/Code-GitHub-brightgreen"></a>
</p>


### News

- **May 2026** — Code released on GitHub.
- **April 2026** — 🎉 Process Reward Agents accepted to **ICML 2026** — see you in Seoul!
- **April 2026** — Preprint released on arXiv.
- **January 2026** — Initial manuscript submitted.

## Install

```bash
conda env create -f environment.yml
conda activate pra_env
pip install -e ".[training]"          # inference + training
# or
pip install -e .                      # inference only
```

### Environment variables

The launchers and CLIs read three roots. All three have sensible in-repo
defaults set in `pra/__init__.py`, so a fresh clone works without exporting
anything:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PRA_DATA_ROOT` | `./data` | Input datasets |
| `PRA_OUTPUT_ROOT` | `./outputs` | Pipeline artifacts (traces, checkpoints, logs) |
| `PRA_RETRIEVER_INDEX` | `./data/faiss_index` | MedCPT FAISS index dir |
| `PRA_CONDA_ENV` | `pra_env` | Conda env activated by SLURM wrappers |

Override any of them if you want artifacts to live elsewhere:

```bash
export PRA_DATA_ROOT=/path/to/data
export PRA_OUTPUT_ROOT=/path/to/outputs
export PRA_RETRIEVER_INDEX=/path/to/index
export PRA_CONDA_ENV=pra_env
```

### Default models and data

The repo is wired to the checkpoints and dataset we release. Swap any of
them via CLI flag or YAML key.

| | Default | Override |
| --- | --- | --- |
| Dataset | `data/medqa_4/{dev,test,train}.jsonl` from [`jind11/MedQA`](https://github.com/jind11/MedQA) | `--input_jsonl_path`, or `input_jsonl_path` in the inference YAML |
| Policy model | `Qwen/Qwen3-4B-Instruct-2507` | `--policy_model_path`, or `policy_model_path` in the inference YAML |
| Reward-model backbone | `Qwen/Qwen3-4B-Instruct-2507` | `--reward_model_backbone_path`, or `reward_model_backbone_path` in `configs/training/qwen3_4b.yaml` |
| Reward model | `process-reward-agents/qwen3-4b-pra-reward-v1.0` | `--reward_model_path`, or `reward_model_path` in the inference YAML |
| Teacher (step labeler) | `Qwen/Qwen3-235B-A22B-Instruct-2507` (FP8) | `--teacher_model_path` on `pra-label` |

Every key in the inference YAML is also accepted as a `--<key>` CLI flag on
`pra-beam`; explicit CLI flags take precedence over YAML values.

### Build the retrieval index (BYO corpora)

We do not redistribute the index files due to mixed licenses on the
source corpora. Download the originals from these sources, chunk them
(e.g. with [`RecursiveCharacterTextSplitter`](https://python.langchain.com/api_reference/text_splitters/character/langchain_text_splitters.character.RecursiveCharacterTextSplitter.html)),
embed with [`ncbi/MedCPT-Article-Encoder`](https://huggingface.co/ncbi/MedCPT-Article-Encoder),
and write `<source>.index` (FAISS `IndexFlatIP`, dim 768) and
`<source>_texts.json` (`[{"text": ..., "source": ...}, ...]`) into
`$PRA_RETRIEVER_INDEX/`.

Sources used in the paper:

| Source       | Where to download                              |
| ------------ | ---------------------------------------------- |
| `cpg`        | [`epfl-llm/guidelines`](https://huggingface.co/datasets/epfl-llm/guidelines) (Meditron) |
| `recop`      | [`guan-wang/ReCOP`](https://huggingface.co/datasets/guan-wang/ReCOP) |
| `textbooks`  | [`jind11/MedQA`](https://github.com/jind11/MedQA) |
| `statpearls` | [NCBI Bookshelf](https://www.ncbi.nlm.nih.gov/books/NBK430685/) |

### Output layout

Each stage writes under `$PRA_OUTPUT_ROOT`:

```
$PRA_OUTPUT_ROOT/
  sampled/    <model>_<mode>_<N>samples_<ts>.json           # pra-sample
  retrieved/  <input_stem>_<version>_<ts>.json              # pra-retrieve
  labeled/    <teacher>_<input_stem>_<ts>/results_list.json # pra-label
  sft/        <run_name>/                                   # pra-sft
  beam/       <config_name>_<job_id>/                       # pra-beam
  logs/       sample|retrieve|label|sft|beam/<date>/<run>/  # SLURM stdout/stderr
```

Each SLURM wrapper takes an optional output path as the last positional
argument. When omitted, it builds a timestamped path under
`$PRA_OUTPUT_ROOT/<stage>/` derived from the input filename, so concurrent
runs never overwrite each other.

## Quick start

The SLURM wrappers under `scripts/slurm/` ship without a `--partition` or
GPU-type filter. Add `--partition=<your_partition>`, change `--gres=gpu:N`
to your cluster's GPU type if needed (e.g. `gpu:H100:N`), and set
`--account=<...>` to match your site before `sbatch`.

### Beam-search inference

`beam_final_selection` chooses `cumulative` (default), `average`,
`forward_discount`, or `recency_weighted`. For rewards r_1...r_T and
`beam_score_gamma` = gamma in (0, 1] (default 0.9), cumulative is
sum(r_t), average is sum(r_t)/T, forward discount is
sum(gamma**(t-1) * r_t), and recency weighting is
sum(gamma**(T-t) * r_t) / sum(gamma**(T-t)). Empty paths score 0 for
all three normalized/discounted methods. Weighted methods retain step rewards
even when candidate tracing is off. Both weighted methods can change ordering
among equal-depth paths; average cannot. At gamma=1, forward discount equals
cumulative and recency weighting equals average. For nonnegative rewards,
forward discount is nondecreasing with length but discounts later additions;
recency weighting is a weighted mean and may rise or fall as a step is added.
Average and an additive per-step length penalty can change final selection
across lengths but cannot reorder equal-depth candidates.
`beam_scoring_scope: final_only` (default) keeps cumulative search ranking and
uses the selected method for the final choice. `search_and_final` also uses it
for pruning, dependency decisions, and selection of the retrieval-query path.
Ties retain candidate order. `beam_completed_policy` defaults to `legacy`;
`archive` retains completed survivors separately. These settings are saved in
the summary and per-question results. A final-only change cannot recover paths
already pruned during search.

Set `PRA_TRACE_BEAM_CANDIDATES=1` to save candidate reasoning text, quality
reward histories, scores, and pruning outcomes. It is off by default; the
effective setting is recorded in the summary and each question's result. The
trace can include sensitive generated text, so protect and retain it accordingly.
Even with candidate tracing off, existing search traces contain queries and
evidence previews, and results include the input question. Summary arguments
include the reward URL; do not put credentials in that URL.

Single run (no sharding):

```bash
# SLURM (3 GPUs: 2 for policy+retriever, 1 for the reward vLLM server)
sbatch scripts/slurm/inference/pra_beam.slurm configs/inference/beam_qwen3_4b.yaml
# -> $PRA_OUTPUT_ROOT/beam/<config_name>_<ts>_<job_id>/

# Local (same 2+1 GPU split)
scripts/local/inference/pra_beam_local.sh configs/inference/beam_qwen3_4b.yaml 0,1,2
# -> $PRA_OUTPUT_ROOT/logs/beam/local_<ts>/
```

The local launcher reads `reward_server_dtype`, `reward_server_max_model_len`,
and `reward_server_gpu_memory_utilization` from YAML, overridden respectively by
`PRA_REWARD_DTYPE`, `PRA_REWARD_MAX_MODEL_LEN`, and
`PRA_REWARD_GPU_MEMORY_UTILIZATION`. These launcher-only settings are independent
of `config_name`; unconfigured values use vLLM defaults. The smoke YAML specifies
`bfloat16`, `4096`, and `0.5`. Older prepared smoke configs lack these keys:
regenerate one, or set those three environment variables before launching it.
The launcher logs its reward options; `gpu_memory_utilization` controls policy.

Optional `inference_seed` in the YAML (or `--inference_seed` on `pra-beam`)
sets the policy vLLM engine seed. `summary.json` records the requested seed and
the engine's resolved seed. When omitted, the vLLM default is unchanged. Fix model versions, input order, sharding,
batching, and runtime environment as well; a seed alone does not guarantee
identical outputs across runs or hardware.

#### Completed beam paths

`beam_completed_policy: legacy` is the default and preserves the existing PRA
implementation: generation expands only active beams; each reward step ranks
new candidates by cumulative score and retains up to the current beam width.
Previously completed beams in that list are not expanded and are discarded when
new candidates replace the list. Pruned candidates are not retained. At EOS a
candidate is complete; at `K_max` every retained candidate is forced complete.
If generation returns no candidates, the controller stops that question and
keeps the remaining list for final selection.

Set `beam_completed_policy: archive` (or pass `--beam_completed_policy archive`
to `pra-beam`) to retain completed paths that survive the usual per-step top-k
pruning. Completed candidates compete with active candidates for slots at the
step where they are created; thereafter the retained completed paths are moved
to a separate archive and do not occupy active beam slots or compete in later
intermediate pruning. Active descendants still compete for up to the current
beam width. Search stops when no active paths remain, at `K_max`, or when no
candidates are returned. The final selection pool is the archive plus any
remaining paths if generation stopped early. Final selection filters
unparsable answers when `beam_require_parsable_answer` is enabled; if none parse,
the result is no answer. Pruned candidates are never archived. The archive is
unbounded: with finite `K_max` its size is at most the sum of the per-step beam
widths, but with an unlimited reasoning budget it can grow without limit.
Archived paths appear in `all_beams`, including for shard merging. This opt-in
mode changes search outcomes and must be recorded as a separate experiment,
not silently compared as the legacy baseline.

Sharded run (parallelize the dataset across N workers; each shard needs its
own reward-model vLLM server, on a distinct port):

```bash
# SLURM array (3 shards): SLURM_ARRAY_TASK_ID becomes shard_id
sbatch --array=0-2 scripts/slurm/inference/pra_beam.slurm configs/inference/beam_qwen3_4b.yaml 3

# Or launch shards by hand
pra-beam --config configs/inference/beam_qwen3_4b.yaml --num_shards 3 --shard_id 0
pra-beam --config configs/inference/beam_qwen3_4b.yaml --num_shards 3 --shard_id 1
pra-beam --config configs/inference/beam_qwen3_4b.yaml --num_shards 3 --shard_id 2

# Local wrapper: auto-selects port 8400 + shard_id
scripts/local/inference/pra_beam_local.sh configs/inference/beam_qwen3_4b.yaml 0,1,2 3 0
scripts/local/inference/pra_beam_local.sh configs/inference/beam_qwen3_4b.yaml 3,4,5 3 1
scripts/local/inference/pra_beam_local.sh configs/inference/beam_qwen3_4b.yaml 6,7,8 3 2

# Merge shard outputs and compute accuracy
pra-merge-shards --trace_dir ./outputs/beam --run_tag beam_qwen3_4b_job123 --num_shards 3
```

All inference hyperparameters live in the YAML under `configs/inference/`
(pass any file via `--config`).

If `VLLM_PORT` is set, both launchers use it. Otherwise `pra-beam` resolves
`reward_model_url` from `$VLLM_PORT_BASE + shard_id` (sharded) or
`$VLLM_PORT_BASE` / a SLURM job-id-derived port (non-sharded).
`VLLM_PORT_BASE` defaults to `8400` to dodge collisions with the usual
dev-server port range; override it if 8400+ is also taken on your host.
The reward prompt uses
`=== REASONING SOLUTION ===` as the reasoning header.

### Reward-model SFT

`pra-sft` renders MedQA options by their original dict keys, matching the
beam-search-time prompt format. To use a different backbone, edit
`reward_model_backbone_path` in `configs/training/qwen3_4b.yaml` (or a
copy).

```bash
# 8 GPUs, DDP via torchrun
sbatch scripts/slurm/training/pra_sft.slurm configs/training/qwen3_4b.yaml
# -> $PRA_OUTPUT_ROOT/sft/<run_name>/
```

### Training-data pipeline

Four stages; each stage's output is the next stage's input. Each stage
auto-names its output under `$PRA_OUTPUT_ROOT`:

```bash
# Stage 0: sample N reasoning chains per MedQA-4 question with the policy
# (input jsonl defaults to $PRA_DATA_ROOT/medqa_4/<mode>.jsonl; pass a 4th arg to override)
sbatch scripts/slurm/data/pra_sample.slurm train Qwen/Qwen3-4B-Instruct-2507 32
# -> $PRA_OUTPUT_ROOT/sampled/Qwen3-4B-Instruct-2507_train_32samples_<ts>.json

# Stage 1: retrieve top-k MedCPT docs for each step (last-2-steps window)
sbatch scripts/slurm/data/pra_retrieve.slurm $PRA_OUTPUT_ROOT/sampled/<...>.json window
# -> $PRA_OUTPUT_ROOT/retrieved/<input_stem>_window_<ts>.json

# Stage 2: label each step with the teacher LLM (Qwen3-235B FP8, 8-GPU TP)
sbatch scripts/slurm/data/pra_label.slurm $PRA_OUTPUT_ROOT/retrieved/<...>.json qwen3-235b
# -> $PRA_OUTPUT_ROOT/labeled/qwen3-235b_<input_stem>_<ts>/results_list.json

# Stage 3: SFT the reward model on the labeled data (see "Reward-model SFT" above)
sbatch scripts/slurm/training/pra_sft.slurm configs/training/qwen3_4b.yaml
# -> $PRA_OUTPUT_ROOT/sft/<run_name>/
```

You can pass an explicit output path as the last positional argument to any
stage wrapper.

## Exploratory study options

The completed 50-question studies and their limitations are recorded in
[`PRA_EXPERIMENT_RECORD_20261208.md`](../PRA_EXPERIMENT_RECORD_20261208.md).
The cohort was reused for exploratory work and is not a held-out benchmark.

Beam inference supports `--one_coherent_step` to append an instruction to
the policy prompt and `--no_evidence` to bypass retrieval and score with an
empty evidence list. The reward system instruction still refers to evidence.
Both options default to off. `--beam_final_selection clipped_cumulative` uses
the sum of quality rewards clipped to `[0.05, 0.95]`; raw rewards remain in the
trace, and nonfinite quality rewards abort this mode. Use
`--beam_scoring_scope search_and_final` to apply that score to pruning as well
as final selection. Archive and legacy completed-path handling remain distinct.

Setting `PRA_ANSWER_POLICY=last_explicit` selects the last explicitly stated
A–D answer across the retained trajectory; without it, historical extraction
is unchanged. `PRA_QUERY_MODEL_PATH` and `PRA_CROSS_MODEL_PATH` optionally
point the retriever at local model snapshots. When `PRA_PROFILE_JSONL` is set,
profiles can include complete policy prompts and raw generated text; the
no-evidence mode also logs reward prompts. Handle these files accordingly.

The local `study50`, `followup50`, and `archive50` scripts capture the specific
study workflow and reference its shared-machine artifacts. Those artifacts,
including the frozen inputs, model snapshots, indexes and outputs, are not
included in the repository. The scripts' shared paths and GPU mapping need
review on another host; never rerun into an existing output directory.

## Layout

```
src/pra/
  inference/         # beam.py, merge_shards.py
  training/          # sft.py
  data/              # sample.py, retrieve.py, label.py
  utils/             # args, stages, retriever, scoring, ...
configs/
  inference/         # YAML configs consumed by pra-beam --config
  training/          # YAML configs consumed by pra-sft --config
scripts/slurm/
  inference/ training/ data/
scripts/local/
  inference/
```

### Citation
```bibtex
@inproceedings{sohn2026processrewardagents,
  title     = {Process Reward Agents for Steering Knowledge-Intensive Reasoning},
  author    = {Jiwoong Sohn and Tomasz Sternal and Kenneth Styppa and Torsten Hoefler and Michael Moor},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2604.09482}
}
```
