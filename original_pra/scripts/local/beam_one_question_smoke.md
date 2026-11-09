# One-question PRA integration smoke test

Prepared against commit `1638b395c585e30c3aeaa2688aad72f95429fb10` using only
new files. The existing checkout, retrieval launcher and validator used by
pending job **8507350** are unchanged. No jobs were submitted or cancelled.

The config copies exactly the first `data/medqa_4/test.jsonl` question into the
job output, samples two candidates, keeps one beam and allows one reasoning
step. `theta_dep: 0` forces retrieval before scoring. Source `textbooks` here
means the **MedQA training-question fixture**, not the paper's textbook corpus.
This checks integration, not baseline reproduction or accuracy.

## Future compute run — not submitted

After job 8507350 succeeds, inspect its log for `INDEX_PATH` and successful
`RETRIEVAL_FIXTURE_SMOKE PASSED`. If it used the default directory, the exact
future command is:

```bash
sbatch /home/suhridd22/Projects/Side_Projects/PRA-NLP/original_pra/scripts/slurm/inference/pra_beam_one_question.slurm /scratch/suhridd22/pra/faiss_index_smoke
```

If the builder selected its collision-safe suffixed directory, replace only
the final argument with that log's `INDEX_PATH`. Do not guess the suffix or
start against a partial fixture. The launcher checks nonempty index, metadata
and validation-result files before environment setup, then checks the
validation result's source and returned texts before starting either model.
This preflight does not revalidate the binary FAISS index; job 8507350's
validator performs that check.

The launcher requests account `ml4science`, partition `a100_normal_q`, three
GPUs, 64 GiB RAM and 30 minutes. The first two allocated GPUs are exposed to
the client: policy uses logical GPU 0, retrieval logical GPU 1. The third runs
the reward server. Both inherit `scripts/arc_env.sh`'s CUDA/13.0.2 setup and
run Python with `LD_LIBRARY_PATH="$CONDA_PREFIX/lib"`. Imports use this
checkout's `src` even if the environment's editable install points elsewhere.
`PRA_SMOKE_REPO_ROOT` can override the checkout location.

Hugging Face offline flags require all checkpoints/tokenizers to be already
cached. This launcher cannot download missing checkpoints. Readiness has a
bounded timeout and checks the server PID; an EXIT trap terminates the server
process group on client failure, timeout, signal or normal completion.

For the future job ID `JOB_ID`, artifacts are under:

```text
/scratch/suhridd22/pra/outputs/beam_one_question/job_JOB_ID/
  question.jsonl                 copied dataset question
  config.yaml                    fully expanded saved config
  launcher.log                   command output and provenance hashes
  reward_server.log              vLLM log
  final_prediction.json          explicit answer and result/trace paths
  beam/beam_one_question_smoke_TIMESTAMP_jobJOB_ID/
    all_medqa_input_outputs.json selected steps, retained beam, evidence/history
    fsm_state_trace.jsonl        retrieval and pruning events
    summary.json                saved arguments and scoring summary
```

The Slurm bootstrap log is
`/scratch/suhridd22/pra/outputs/logs/retrieval_smoke/beam_one_question_JOB_ID.log`.
Its parent is the same log directory used by the queued retrieval launcher.
Existing job-output directories are rejected rather than overwritten.
If no answer parses, the exporter still writes `final_prediction.json` with
a null answer and exits unsuccessfully so the failed smoke test is visible.

## Lightweight offline verification

From the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 /home/suhridd22/.conda/envs/pra_env/bin/python original_pra/scripts/local/test_beam_one_question_offline.py
bash -n original_pra/scripts/slurm/inference/pra_beam_one_question.slurm
```

The test substitutes vLLM, tokenizer and retriever modules before importing
`pra.inference.beam`. It runs the real `beam.main`, reasoning stage,
reward/search stages, `BeamTrace`, reward parser, pruning and result writer.
Only model initialization/generation, retrieval initialization/calls and the
reward transport are stubbed. Synthetic candidates are emitted low-score
first; assertions verify one retrieval, evidence in both reward prompts,
scores 0.1/0.9, retention of only the second candidate, saved trace and final
prediction A. These synthetic rewards do not measure question accuracy.

It also exercises config expansion and the real `beam.parse_args`, checks
launcher syntax, tests missing-index/metadata/validation-result errors before
environment activation, and asserts neither torch nor FAISS was imported.
Artifacts are retained in the printed temporary directory outside the repo.
No dependencies were installed or changed.

GPU policy/retriever execution, real reward HTTP calls, cached checkpoint
availability, Slurm GPU assignment, server readiness and process cleanup on
an actual compute node remain unverified. They require the future job.
