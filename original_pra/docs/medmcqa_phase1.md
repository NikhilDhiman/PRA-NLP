# MedMCQA Phase 1

## Source and split

The converter reads the official `train` parquet from revision
`91c6572c454088bf71b679ad90aa8dffcd0d5868` and verifies its SHA-256 before
reading any rows. The project uses that split exclusively.
[Pinned MedMCQA dataset card](https://huggingface.co/datasets/openlifescienceai/medmcqa/blob/91c6572c454088bf71b679ad90aa8dffcd0d5868/README.md)

| Count | Rows |
| --- | ---: |
| Official train | 182,822 |
| Excluded as members of normalized duplicate groups | 150 |
| Excluded for inline answer or explanation markers | 4 |
| Eligible and unselected | 0 |
| Development | 18,256 |
| Index training | 164,312 |
| Held-out | 100 |
| Source ID overlap across all three split pairs | 0 |
| Normalized question overlap across all three split pairs | 0 |

The converter excludes every member of a duplicate group after Unicode NFKC
normalization, case folding, and whitespace collapse. It ranks the remaining
rows by SHA-256 of the UTF-8 string `42:<id>` with source ID as a tie-breaker.
The 100 rows beginning at zero-based rank 26 retain the original held-out
assignment. The first tenth of the remaining eligible rows go to development, and the
rest supply the retrieval index. The held-out files
matched the pilot exports byte for byte and the subset remains unevaluated.

Under `/data/nikhildhiman/PRA/data/medmcqa/`, `phase1_manifest.json` records
the selected IDs in order, the source digest, counts, and procedure.
`exclusions.jsonl` records each excluded ID and reason.

To reproduce from `original_pra/` with PyArrow installed:

```bash
export PRA_DATA_ROOT=/data/nikhildhiman/PRA/data
mkdir -p "$PRA_DATA_ROOT/medmcqa/raw"
curl -fL 'https://huggingface.co/datasets/openlifescienceai/medmcqa/resolve/91c6572c454088bf71b679ad90aa8dffcd0d5868/data/train-00000-of-00001.parquet' \
  -o "$PRA_DATA_ROOT/medmcqa/raw/train-00000-of-00001.parquet"
python scripts/prepare_medmcqa.py --data-root "$PRA_DATA_ROOT"
```

## Answer mapping and inference audit

The pinned dataset card declares zero-based `cop` class labels `a–d`.
The following labeled train rows independently confirm the field order and
corresponding answer text. PRA scoring expects uppercase letters.

| `cop` | Source field | PRA label | Source ID | Corresponding option text |
| ---: | --- | --- | --- | --- |
| 0 | `opa` | A | `08255d75-8015-4389-b7ce-7621634c98d2` | Calcification of disc |
| 1 | `opb` | B | `108ff605-0712-4a5b-8a74-aa8cbefc3d07` | Demonstrations |
| 2 | `opc` | C | `e3d3c4e1-4fb2-45e7-9f88-247cc8f373b3` | Vitamin B12 |
| 3 | `opd` | D | `509f300d-f354-48fb-a2c9-fb1a55cb8e00` | Corneal ulceration |

All 182,668 exported rows were checked against the parquet for exact question
text, option text and order, and reference label. Four additional source rows
were excluded for inline answer or explanation markers in question or choice
text. The converter rejects empty or non-text options and labels outside the
four supported integers.

- `scripts/prepare_medmcqa.py` reads only the required parquet columns.
  `dev.jsonl`, `held_out.jsonl`, and `index_train.jsonl` carry `id`,
  `question`, and ordered `options`. The index-training export has no reference file. References are keyed by ID in `references/dev.json` and
  `references/held_out.json`.
- `pra.inference.beam.load_inputs` enforces that allowlist and option order in
  separate-reference mode. The beam runner opens the reference file after
  inference finishes, then passes the resulting map to the existing scorer.
- `BeamTrace` supplies question and choices to policy and reward prompts.
  The policy also receives prior generated steps. Retriever queries use the
  question and generated reasoning. `run_search_beam` supplies retrieved
  text to `after_search`, which caps and stores it for the reward prompt.
  `run_reason_beam` sends the policy prompts to vLLM, and `call_mu_phi`
  serializes the reward prompt and sampling parameters into the completion
  request.
- Policy prefix caching is disabled in the original YAML. The retriever
  singleton holds models and indexed corpora, and each beam trace holds its
  own retrieved evidence. The reviewed beam path has no persistent
  question-answer or response cache. Reward-server cache settings could
  not be inspected because the configured endpoint was unavailable.
- The offline regression exercises the normal beam loop with stubbed
  dependencies and inspects policy arguments, retrieval queries, and JSON
  passed to the HTTP transport. It also checks all four mappings, malformed
  inputs, and a reference file that becomes available only at the last
  mocked reward response. Policy, query, and serialized reward payloads for
  the first three actual development rows were also inspected offline using
  a stub tokenizer, reasoning, and evidence. Zero live requests were sent.

Run the regression with `PYTHONPATH=src python scripts/local/test_beam_one_question_offline.py`.

## MedMCQA retrieval index

The existing MedCPT index builder reads only `index_train.jsonl` and embeds
the question followed by the ordered choices. The generated sources use
the `medmcqa` prefix in `$PRA_DATA_ROOT/faiss_index`.

```bash
export PRA_DATA_ROOT=/data/nikhildhiman/PRA/data
.venv/bin/python -u -m pra.data.build_medqa_index \
  --input "$PRA_DATA_ROOT/medmcqa/index_train.jsonl" \
  --source-path medmcqa/index_train.jsonl \
  --output-dir "$PRA_DATA_ROOT/faiss_index" --source medmcqa
```

The build used a cached copy of `ncbi/MedCPT-Article-Encoder` via
`--model /tmp/pra-jama-medcpt-article`. The encoder weights SHA-256 is
`a5d5ffe4d8666c1d0aa15f371b94fc3492ca8f927e5621abd4b3ee9fc845b0f3`.
The build log is
`/data/nikhildhiman/PRA/outputs/logs/beam/medmcqa_phase1/index-build.log`.
The saved index has 164,312 768-dimensional inner-product vectors. Every
document's text and ID matched the corresponding index-training export, and
no development or held-out ID was indexed. Real MedCPT query encoding,
FAISS search, and reranking passed for three development questions.
The verification log is
`/data/nikhildhiman/PRA/outputs/logs/beam/medmcqa_phase1/index-verification.log`.

A MedMCQA-backed beam run uses `--retriever_sources medmcqa --sample_size 18256`
with the original YAML and the current development paths. Changing the
retrieval source makes this a MedMCQA-backed configuration.

## Original PRA baseline attempt before the index-training split

Run from `original_pra/`. The command uses the repository's `.venv` and the
original YAML at repository HEAD `5d9facc8f5eb227412c780180ec4e1b7d5b94b5c`.
The YAML SHA-256 is
`10f58bb1f7c63d60029f5b268708a56120f39abff667f68eb58a363b842b820b`.
The sample-size override covered every development row in the earlier two-way split. The original model,
search, reward, scoring, and final-selection settings apply.

```bash
export PRA_DATA_ROOT=/data/nikhildhiman/PRA/data
export PRA_RETRIEVER_INDEX="$PRA_DATA_ROOT/faiss_index"
export PRA_OUTPUT_ROOT=/data/nikhildhiman/PRA/outputs
export PYTHONPATH=src
export HF_HUB_OFFLINE=1
.venv/bin/pra-beam --config configs/inference/beam_qwen3_4b.yaml \
  --config_name beam_qwen3_4b_medmcqa_phase1_all \
  --input_jsonl_path "$PRA_DATA_ROOT/medmcqa/dev.jsonl" \
  --answer_references_path "$PRA_DATA_ROOT/medmcqa/references/dev.json" \
  --sample_size 182568 --reward_model_url http://localhost:8400/v1/completions
```

| Metric | Result |
| --- | --- |
| Development questions loaded | 182,568 |
| Attempted / completed / graded | 0 / 0 / 0 |
| Accuracy (correct / total graded) | Unavailable (0 / 0) |
| Failures | One startup failure before any question was attempted |
| Predictions | None produced |
| Attempt log | `/data/nikhildhiman/PRA/outputs/logs/beam/medmcqa_phase1/full-dev-attempt.log` |

The CLI imported successfully and stopped while initializing MedCPT because
`/data/nikhildhiman/PRA/data/faiss_index/cpg_texts.json` was missing. The
`cpg`, `recop`, `textbooks`, and `statpearls` evidence pairs were all absent.
Their provenance and absence of MedMCQA reference material therefore remain
unverified. The reward endpoint on port 8400 also refused connections.
The offline regression passed in the project environment.

A completed run writes `all_medqa_input_outputs.json`, `summary.json`, and
`fsm_state_trace.jsonl` under
`$PRA_OUTPUT_ROOT/beam/beam_qwen3_4b_medmcqa_phase1_all_<timestamp>/`.

## Fixed 26-question MedMCQA-backed pilot

The pilot takes the first 26 development IDs in manifest order. It uses the
original `beam_qwen3_4b.yaml`, the original Qwen3 policy and PRA reward
checkpoints, and the verified MedMCQA retrieval source requested for this
pipeline. Beam width 4, 16 candidates, 10 steps, retrieval top-200 with
reranking to 64, cumulative selection, sampling, and scoring follow the
original YAML. The reward checkpoint revision is
`915fdca757c69372d3cf554a209ca4235e0c5c01`. The launcher starts it on GPU 3
and runs policy and retrieval on GPUs 0 and 1.

The first launch failed before evaluation because the checkpoint's default
262,144-token context required 36 GiB of KV cache. The retry uses a 65,536-token
serving context and a GPU memory fraction of 0.70 for both engines. These
overrides leave the 4,096-token generation budget per reasoning step intact.
The exact launcher and selection are in
`/data/nikhildhiman/PRA/outputs/logs/beam/medmcqa_phase1/pilot26-context-fit/`
as `run.sh` and `selection.json`. The same directory contains `beam.log`
and `reward-server.log`.

The pilot finished with **19/26 correct (73.08%)**. All 26 selected questions
were attempted, completed, and graded. Seven predictions were wrong and zero
were unparsed. There were no question-level failures. The first startup
failure affected zero questions. The completed run made 133 per-question
retrieval calls and the reward server returned HTTP 200 for all 7,072
completion requests. The saved predictions were independently matched by ID
to the pilot selection and regraded against the evaluator references.
The held-out subset was not evaluated.

The run directory is
`/data/nikhildhiman/PRA/outputs/beam/beam_qwen3_4b_medmcqa_pilot26_20261125_190524/`.
It contains the predictions in `all_medqa_input_outputs.json`, the effective
configuration and accuracy in `summary.json`, and the retrieval and beam
history in `fsm_state_trace.jsonl`.
