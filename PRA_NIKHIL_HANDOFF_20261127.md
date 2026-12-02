# PRA handoff for Nikhil — 27 November 2026

## Current status — 2 December 2026

The full evaluation is complete. All 17,112 question-method evaluations have saved outputs and successful launcher/tee statuses. The runner has exited.

| Dataset | Cumulative | Forward discount | Recency weighted |
| --- | ---: | ---: | ---: |
| JAMA Challenge | 1,521 | 1,521 | 1,521 |
| Official MedMCQA validation | 4,183 | 4,183 | 4,183 |
| Total | 5,704 | 5,704 | 5,704 |

The shared evaluation root is `/data/nikhildhiman/PRA/outputs/local_setup/PRA_FULL_EVALUATION_20261127`.

- `inputs/` contains the verified labeled evaluation inputs.
- `runs/<dataset>/batch_<offset>/<method>/attempt_<timestamp>/` contains successful and interrupted attempts. Use complete successful attempts with the expected question IDs for analysis.
- Each successful attempt contains `status.txt`, `launcher.log`, `profile.jsonl`, `gpu_samples.csv`, `cpu_user_rss_samples.txt`, reward-server logs, and `beam/<run>/` with the full result JSON, candidate trace and resolved summary.
- `runner.log` records batch execution and recovery. `provenance/` records the evaluation code, environment and configuration.
- `report/jama_1300/JAMA_1300_comparison.ipynb` and `report.html` contain the executed interim analysis on 1,300 matched questions, plus a separately labeled latest accuracy chart on all 1,521 JAMA questions. CSV tables, PNG/PDF figures and source manifests are alongside them.

### Remaining work

1. Generate the final notebook and HTML report for all 1,521 JAMA questions and all 4,183 MedMCQA validation questions, with separate dataset analyses. Preserve the interim report.
2. Verify matched question coverage, unique successful attempts, labels and configuration consistency before aggregating. Keep interrupted attempts and smoke checks in provenance and account for their resource costs separately from the successful-run comparison.
3. Produce full-dataset accuracy and PRA selection diagnostics, paired uncertainty, length and reward curves, trajectory divergence and same-pool replay, illustrative candidate trees, and time/GPU/CPU/token/retrieval comparisons from the saved artifacts.
4. Interpret the three methods as inference-time aggregation rules over one fixed reward checkpoint. The PRA paper describes MedQA-derived teacher supervision. The cumulative path sum is distinct from the reward model's supervised training loss. Checkpoint training-regime provenance and residual dataset/evidence overlap limitations remain documented uncertainties.
5. Complete collaborator write/execute access once a Linux username or shared group is supplied. Artifacts are readable through existing mode bits. Automatic approval review rejected world-write access to the full tree, so targeted permissions remain pending.

The dated handoff and progress entries below provide the earlier state of the project.


**Start here.** This bundle brings the current handoff, historical reports, small previously personal artifacts, and links to shared runs/indexes into one directory. The experiment is in development: no result below is a final benchmark or a claim of exact PRA-paper reproduction. Paths are on `pandemic-da`.

Bundle: `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_NIKHIL_HANDOFF_20261127` (abbreviated `H` below). Open `H/reports/04_TWELVE_QUESTION_BROADER_REPORT.md` for the latest paired results and `H/reports/01_K10_CONTROLLER_AUDIT.md` for controller details. `H/reports/HISTORICAL_*` are preserved context; their next-step lists and branch descriptions are superseded by this document.

## Goal and current position

We want to test whether aggregating PRA step-quality rewards differently during beam search changes which reasoning trajectories survive. Primary comparison uses `beam_scoring_scope: search_and_final`, with a fixed question set, evidence indexes, model checkpoints, generation parameters, seed, completed-path policy, and configured search budget. Compare:

- cumulative: sum of step rewards;
- forward discount: `sum(gamma**(t-1) * r_t)`;
- recency weighted: `sum(gamma**(T-t) * r_t) / sum(gamma**(T-t))`.

Use gamma 0.9 as the current **initial development value**, not an optimized choice. In normal lockstep expansion, active candidate paths have equal lengths: average scoring divides by the same number and a simple additive length penalty subtracts the same amount, so neither changes their ordering. They can be final-selection diagnostics for a mixed-length eligible pool. Forward/recency can reorder same-depth paths. A common seed does not guarantee the same candidates after, or even before, runs diverge.

Current code has cumulative as its default and supports both weighted methods. `search_and_final` affects pruning and final selection; with a positive search threshold it can also change top-beam dependency routing and the best-proposed retrieval-query path. Always-search skips that preliminary scoring pass. Keep the completed policy fixed in a comparison: the latest pilot used `legacy`, which can drop previously completed survivors when active siblings expand. `archive` retains top-width completed survivors separately, but changes the lifecycle and belongs in a separate controlled block.

## Checkout and safe update

On 2026-11-27 Suhrid's checkout `/home/suhridd22/PRA-NLP` was clean on `main`, HEAD `36324aa8142332a8366bd8d53f75f54e21420144` ("Add weighted beam scoring and profiling instrumentation"); its **local cached** `origin/main` matched HEAD. Suhrid reports the commit was pushed. A fresh noninteractive `git ls-remote` from this sandbox failed with SSH public-key permission denied, so a live remote tip was not independently verified. Do not rely on the cached ref as proof of live state. His home directory is mode 750; use your own checkout rather than paths under it.

In your own existing checkout, inspect and preserve work before fetching or switching:

```bash
cd /path/to/your/PRA-NLP
git status --short --branch
git branch -vv
git log --oneline --decorate --all -12
git remote -v
# If anything is modified or untracked, inspect and preserve it first.
git fetch origin
git status --short --branch
git log --oneline --decorate --graph --all -15
# Only when your checkout is clean and main is safe to update:
git switch main                 # if main does not exist: git switch -c main --track origin/main
git merge --ff-only origin/main
git merge-base --is-ancestor 36324aa8142332a8366bd8d53f75f54e21420144 HEAD
printf 'contains required commit: exit=%s\n' "$?"
git status --short --branch
```

If `--ff-only` fails, the branch has diverged; inspect and resolve with the owner, never reset or overwrite work. For an exact repeat, record HEAD and verify that it is the pilot revision; a newer commit can change code even if it contains `36324aa`. Authenticate interactively if needed; do not provide passphrases to Codex.

Key repository paths relative to your checkout:

- `original_pra/src/pra/utils/scoring.py`, `trace_beam.py`, `types.py`, `args.py`, `original_pra/src/pra/inference/beam.py`: scoring, histories, routing and config.
- `original_pra/src/pra/utils/profile.py`, `reward_model.py`, `retriever.py`, `stages.py`, `stages_beam.py`: opt-in instrumentation and inference stages.
- `original_pra/scripts/local/inference/profile_beam_local.sh`: fresh-run GPU/CPU sampler and launcher, with separate launcher/tee statuses.
- `original_pra/tests/test_weighted_scoring.py`, `test_beam_path_scoring.py`, `test_beam_completed.py`, `test_profile.py`, `test_retriever_faiss_ids.py`; docs `original_pra/README.md` and `original_pra/docs/beam_budget_and_profiling.md`. The prior checkout passed 26 offline tests. Run in your own environment: `PYTHONPATH=original_pra/src PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s original_pra/tests -q` and `git diff --check`.
- JAMA data and a JAMA question index are already tracked in the repository from earlier work; this handoff does not add datasets or indexes to Git. Do not use that question index as evidence.

## Evidence, splits and held-out sets

Four-source directory: `/data/nikhildhiman/PRA/data/pra_four_source_20261126_suhrid` (`H/links/four_evidence_indexes`). The retriever expects `<source>.index` and `<source>_texts.json`. All eight links resolved for Suhrid and their hashes were rechecked before and after the 12-question pilot. Each index is FAISS IndexFlatIP, dimension 768, with matching text counts. The index audit and all SHA-256 values are in `H/links/four_evidence_indexes/index_audit.json` and the pilot's `index_audit.json`.

| Evidence source | Vectors / metadata | Original pair and provenance |
| --- | ---: | --- |
| cpg | 524,074 | `H/links/cpg_recop_provenance/cpg/`: `final_manifest.json`, `scan_manifest.json`, `validation_report.json`; source `epfl-llm/guidelines` revision `a8f0269471088e4c8aafe2319f30c14b2fad82bc`. |
| recop | 22,427 | `H/links/cpg_recop_provenance/recop/`: `build_manifest.json`, `validation_report.json`, source Parquet and build logs; revision `3d43a6737a1eef7ed4fe9060168a06a4c537b58d`. |
| textbooks | 99,084 | `/data/nikhildhiman/PRA/data/textbooks/index_XX0HzQ/manifest.json`, `build.py`, `SHA256SUMS`; `/data/nikhildhiman/PRA/data/textbooks/medqa_source_VneL5c/snapshot.json`; smoke `/data/nikhildhiman/PRA/data/textbooks/retrieval_smoke_R1m5YR/report.json`. Textbook reuse terms remain unverified. |
| statpearls | 254,031 | `/data/nikhildhiman/PRA/data/statpearls/index_LqNwhM/manifest.json`, `build.py`, `SHA256SUMS`; source snapshot `/data/nikhildhiman/PRA/data/statpearls/statpearls_20261122_wMikcY/snapshot.txt`; extraction `/data/nikhildhiman/PRA/data/statpearls/extraction_full_GKQfBM/report.json`; smoke `/data/nikhildhiman/PRA/data/statpearls/retrieval_smoke_7E18or/report.json`. |

All four indexes contain evidence passages. Article encoder snapshot is `d05a736da4bb84ee4057b7f7999485be6ed85465`. Prior independent validation checked hashes, index/metadata counts, nonempty texts, dimensions and metrics; prior builders reported sampled re-embedding checks. The individual retrieval smokes show useful topical passages but imperfect ranking; they do not establish exact paper reproduction. Source chunking, corpus versions, distribution rights and possible question overlap remain important limitations. Do not rebuild existing indexes just to run diagnostics.

MedMCQA and JAMA are question-answering **inputs**, not the four passage corpora. MedMCQA train revision `91c6572c454088bf71b679ad90aa8dffcd0d5868`; your shared files are `H/links/nikhil_medmcqa_data/`. Older provisional ID split was 9,115 reward and 9,115 scoring candidates (26 earlier pilot IDs excluded). The later conservative screened allocation is 8,965 reward and 8,665 scoring IDs in `H/assets/split_audit/screened_semantic_sample_manifest.json`; original allocations and exclusions were preserved. All retained development labels were checked against raw numeric `cop` (0–3 maps to A–D) and raw options. These sets are **provisional, not leakage-free**: see `H/assets/split_audit/REVIEW.md`, `H/assets/earlier_overlap_audits/lexical_overlap.json`, and `evidence_exact_overlap.json`. Lexical groups can have false positives, while semantic paraphrases, short questions, answer keys/options and passage overlap are not exhaustively cleared. The MedMCQA question index contains questions/options and can retrieve near-duplicates; do not substitute it for evidence.

Official MedMCQA validation (4,183 rows) is reserved for **final in-domain evaluation**, not tuning. Reservation metadata is `H/assets/official_validation_reservation.json`; upstream pinned validation file SHA-256 is `b768a1ea34afc9f80d3106d9b21f80fa8a00ec450a1f6cd641af72ca9e591021`. The only verified local Parquet copy is under Suhrid's inaccessible `/home/suhridd22/PRA-NLP/.pra-local/medmcqa_reserved_validation_91c6572_20261126/validation.parquet`; it was deliberately not copied into this bundle. Reacquire the pinned upstream file and verify its hash when final evaluation is authorized, or arrange narrowly scoped access. Earlier validation overlap checks did not tune scores.

JAMA (`JesseLiu/Jama_challenge`, revision recorded as `9efeae6`, local 1,521 = 1,217/152/152 train/dev/test) is reserved for later cross-dataset evaluation, not hyperparameter tuning. Labels matched processed options and raw answer letters, but two train question strings, 12 train and two test option sets, and five train answer texts differed from local raw records. Audit these transformations before claims. Existing exact full-question evidence checks excluded very short questions and do not clear paraphrases or answer-key overlap.

## Latest resolved development configuration

The reference config is `H/links/twelve_question_paired_pilot/cumulative.yaml`; forward/recency YAMLs are next to it and differ only in score method, config name, and trace output path. They are historical: their trace directories already exist. Never rerun them unchanged into old output directories. A portable **repeat template** is `H/templates/cumulative_repeat.yaml`; it uses the same shared 12-question input and `${PRA_DIAG_OUTPUT}` for a new trace directory. It still needs your own checkout, model environment, writable output path, GPU and port checks.

Settings actually used: `beam_width=3` (B), `beam_candidates=3` (b per active parent), `K_max=10`, four sources, `theta_dep=0`, `theta_qual=0.5` (inactive in the current beam code), `beam_completed_policy=legacy`, `beam_scoring_scope=search_and_final`, gamma 0.9, inference seed 123. `retriever_topk=5` means **five FAISS hits per source**, at most 20 combined passages per query; `retriever_rerank_topk=2` is a separate global cross-encoder rerank cutoff and `max_docs=2` limits documents passed to reward. Reranking is enabled, one worker, last two steps used in queries. Query and cross-encoder inputs truncate at 512 tokens; actual truncation counts were not instrumented.

Policy `Qwen/Qwen3-4B-Instruct-2507` snapshot `cdbee75f17c01a7cc42f958dc650907174af0554`; reward `process-reward-agents/qwen3-4b-pra-reward-v1.0` snapshot `915fdca757c69372d3cf554a209ca4235e0c5c01`; query encoder `ncbi/MedCPT-Query-Encoder` snapshot `d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc`; cross encoder `ncbi/MedCPT-Cross-Encoder` snapshot `71caf65d4927987813984f54c284405a13fcca49`. These hashes are recorded in the pilot `model_refs_postrun.json`; the associated paths in its `model_snapshots.txt` are Suhrid's personal cache and are not portable. In your environment acquire/verify the exact snapshots without replacing your own caches; note that inference currently loads query/cross encoders by model name. Record and verify resolved revisions, or use a separately controlled offline cache.

Other settings: max 512 generated policy tokens **per candidate per expansion**, policy and reward context limits 8192, policy/reward GPU utilization targets 0.5, TP=1, reward dtype bfloat16, temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.1, no prefix caching, `kmax_no_stop=true`, batch sizes 1 and max workers 1. Pilot GPU mapping was physical 0 policy, 1 retriever/reranker, 2 reward. Inspect `summary.json` args for the complete resolved config. Check your allocation rather than assuming these GPU IDs are idle.

`theta_dep<=0` skips the preliminary reward pass, forces search on each expansion, then scores all candidates with the shared evidence. At a positive threshold, all candidates get a no-evidence preliminary reward; search occurs when the maximum dependency of the top-width candidates is >= threshold, then all candidates are rescored with evidence. `theta_qual` is parsed/stored but is not used for a beam-controller decision. The paper describes separately trained always-search and selective-search agents; the available checkpoint lacks a model card establishing which regime its weights use. A positive threshold is **not** established as meaningful selective retrieval; keep theta_dep=0 as reference until provenance and no-evidence scores are independently validated. See `H/reports/01_K10_CONTROLLER_AUDIT.md` for reward parser details and its differences from exact two-token logits.

## What is complete and what it means

- One-question four-source integration completed with a parsable prediction, 5 searches and 10 previews matched back to indexed passages; mixed relevance and placeholder gold mean it is an integration, not a score. Portable archived config, logs, trace and full-passage audit are in `H/assets/four_source_integration/`.
- Two-question K=10 cumulative engineering profile finished with 60 candidates/reward calls and no unparsed answers, but both paths stopped at four steps. Full records are in `H/assets/k10_two_question_profile/`. A separate six-question cumulative profile and depth-10 probe are in `H/assets/six_question_profiles/`; their summaries are in `H/reports/02_WEIGHTED_SCORING_PROFILE.md`.
- Six-question paired scoring pilot: `H/links/six_question_paired_pilot/REPORT.md` and `analysis.json`, configs/input manifest in the same directory. All three methods gave the same parsed predictions (5/6 matched reference); a recorded cumulative pool at step 2 would retain a different candidate under forward discount when rescored on the same pool.
- Broader fixed 12-question pilot: `H/links/twelve_question_paired_pilot/REPORT.md`, `PER_QUESTION.md`, `analysis.json`, `input_manifest.json`, `questions.jsonl`, `cumulative.yaml`, `forward_discount.yaml`, `recency_weighted.yaml`. All three methods produced the same parsed answer for each question and all 12 matched references; this is a small screened development pilot, not a final estimate. Cumulative/forward/recency runs took 273/313/263 s including startup, with 489/525/501 candidates and reward calls, and 64/68/65 searches. Max sampled GPU memory on physical 0/1/2 was 23903/2561/23349 MiB. GPU sampling is one second and CPU RSS is user-wide; neither is an exclusive instantaneous peak.
- Broad pilot policy candidates that stopped at the 512-token limit: cumulative 14, forward 37, recency 5. No reward score-parser fallback was used and no answers were unparsed. Raw numeric reward-text parse errors can occur even when the logprob readout succeeds. Cross-encoder/query input truncation and reward output finish reasons were not captured.
- Same-pool replay: all 197 recorded finalized pools had complete reward histories and reproduced recorded survivor sets. Cumulative vs forward retained different top-B sets in 5/197 pools, cumulative vs recency in 3/197, forward vs recency in 7/197; none of those set changes was at an exact cutoff tie. These are expansion events across runs, possibly repeated, not independent questions. Replaying a pruned path cannot tell what it would later generate, retrieve or score.
- Initial recency-run first-step candidate texts differed for 11/12 questions versus both other runs, although all used seed 123; these first candidates are generated before path scoring. Thus independent-run differences cannot automatically be attributed to the scoring formula. Candidate traces record scored candidate steps, reward histories, original candidate indices and survivor markers, not unseen alternative futures.

For each 12-question run, the exact status, launcher and reward server logs, metrics and trace locations are:

```text
H/links/twelve_question_paired_pilot/cumulative/{status.txt,launcher.log,profile.jsonl,gpu_samples.csv,cpu_user_rss_samples.txt}
H/links/twelve_question_paired_pilot/cumulative/logs/beam/local_20261127_001517/vllm_server.log
H/links/twelve_question_paired_pilot/cumulative/beam/BROAD_DEV_CUMULATIVE_20261127_001943/{summary.json,fsm_state_trace.jsonl,all_medqa_input_outputs.json}
H/links/twelve_question_paired_pilot/forward_discount/{status.txt,launcher.log,profile.jsonl,gpu_samples.csv,cpu_user_rss_samples.txt}
H/links/twelve_question_paired_pilot/forward_discount/logs/beam/local_20261127_002009/vllm_server.log
H/links/twelve_question_paired_pilot/forward_discount/beam/BROAD_DEV_FORWARD_DISCOUNT_20261127_002516/{summary.json,fsm_state_trace.jsonl,all_medqa_input_outputs.json}
H/links/twelve_question_paired_pilot/recency_weighted/{status.txt,launcher.log,profile.jsonl,gpu_samples.csv,cpu_user_rss_samples.txt}
H/links/twelve_question_paired_pilot/recency_weighted/logs/beam/local_20261127_002536/vllm_server.log
H/links/twelve_question_paired_pilot/recency_weighted/beam/BROAD_DEV_RECENCY_WEIGHTED_20261127_002952/{summary.json,fsm_state_trace.jsonl,all_medqa_input_outputs.json}
```

All launcher/tee statuses were 0/0. `H/links/twelve_question_paired_pilot/analyze_v5.py` is the replay analysis, `analysis.json` holds pool-level and paired data, `first_step_text_check.json` records the early-generation check, and `postrun_verification.json`, `model_refs_postrun.json`, `code_snapshot.tar.gz`, `tracked_changes.patch` record provenance. Traces and logs contain questions, generated text, document previews and references; do not distribute them casually.

## Access and portability

Suhrid could read all eight index links and their targets and the 12- and six-question paired-run trees. A recursive check found their directories traversable and files readable by **other** mode bits; this does not prove ACL or actual Nikhil-account access. `getfacl` was unavailable, and a noninteractive attempt to test as Nikhil could not run in the sandbox. No broad home permissions were changed. From Nikhil's own account, use read-only checks:

```bash
H=/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_NIKHIL_HANDOFF_20261127
id
for f in cpg.index cpg_texts.json recop.index recop_texts.json textbooks.index textbooks_texts.json statpearls.index statpearls_texts.json; do
  test -r "$H/links/four_evidence_indexes/$f" && printf 'OK %s -> %s\n' "$f" "$(readlink -f "$H/links/four_evidence_indexes/$f")" || printf 'UNREADABLE %s\n' "$f"
done
test -r "$H/README.md" && test -r "$H/assets/split_audit/screened_semantic_sample_manifest.json" && echo 'handoff and screened manifest readable'
test -r "$H/links/twelve_question_paired_pilot/analysis.json" && echo 'paired analysis readable'
namei -l "$H/links/four_evidence_indexes/cpg.index"
```

If blocked, ask the relevant owner for narrowly scoped access; do not widen `/home/suhridd22`. The bundle copies the formerly personal split and overlap audits into `H/assets/split_audit` and `H/assets/earlier_overlap_audits`; the 1-question integration, 2-question K=10, and six-question profile records are copied to the other named `H/assets/` directories. Their original `/home/suhridd22/PRA-NLP/.pra-local/...` references in old reports, manifests, configs, and builder scripts are historical and may not run. The original validation Parquet and the model caches remain personal/inaccessible; only their reservation metadata and model IDs/revisions are supplied. Large index files remain in `/data`, not duplicated. Source data and inference outputs can have licensing or confidentiality restrictions; verify before sharing further.

## Next steps, in order

1. **Not yet done:** repeat the exact 12-question cumulative configuration once, into a new output location, and compare first-step candidate text and request ordering against the existing cumulative trace. Record actual resolved models, request order, seed, configs, status and any nondeterminism. Start with the same 512-token cap; do not infer identical candidates from the seed.
2. **Not yet done:** inspect the recorded length-stopped candidate generations; on a predeclared small development subset compare 512 to a larger per-candidate cap, with policy/reward contexts checked and only the cap varied. Record resource costs, missing answers and finish reasons.
3. **Not yet done:** instrument and measure query-encoder and cross-encoder token truncation, including counts and lengths without leaking reference answers into prompts or indexes.
4. Continue semantic, exact/near-duplicate, answer-key and evidence-overlap audits and the JAMA raw/processed text review. Keep official validation reserved for final in-domain evaluation and JAMA for later cross-dataset evaluation; do not tune on either.
5. Only after these diagnostics, freeze a development question set, checkpoint/corpus versions, gamma and budget and run a broader paired `search_and_final` comparison. Hold lifecycle and actual search settings fixed, report actual work, and treat same-pool replay and independently generated trajectories separately. Do not increase beam/retrieval depth solely from the existing small profiles.

## Ready-to-paste prompt for your Codex session

```text
Read /data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_NIKHIL_HANDOFF_20261127/README.md in full and inspect its linked latest report. Work in my own PRA-NLP checkout. First show hostname, branch, HEAD, upstream, git status, remote refs and my access to the shared bundle, four index pairs and prior paired outputs. Preserve all my uncommitted and untracked work; do not reset, overwrite outputs, widen another user's home permissions, rebuild indexes, commit or push. Fetch interactively only if authentication is available and fast-forward only after checking my checkout. Check whether my code contains commit 36324aa and record the exact HEAD and resolved model revisions; do not claim an exact repeat if they differ.

Perform the next bounded diagnostic: repeat the recorded 12-question cumulative, theta_dep=0, legacy, B=3, b=3, K_max=10, depth=5 configuration with the same generation parameters and seed 123. Verify the shared input SHA-256 and index hashes, ensure labels are excluded from policy/reward prompts, and compare first-step candidates and request order with the prior cumulative trace. Use the shared H/templates/cumulative_repeat.yaml only after adapting/verifying model caches, GPU mapping and a new absolute PRA_DIAG_OUTPUT; never use an old trace directory. Inspect GPU compute usage and free memory immediately before starting, confirm the chosen port is free, and do not alter anyone else's active process. Use the committed scripts/local/inference/profile_beam_local.sh from original_pra, a unique output directory that does not yet exist, and capture separate numeric launcher and tee statuses, full resolved config, model/index/input/code provenance, candidate trace, token/call counts, wall time and sampled GPU/CPU memory. Preserve stdout/stderr and any failures. If GPU access, model revisions or permissions are unavailable, do all independent read-only checks and provide exact interactive commands; do not launch an uncontrolled alternative.

Then inspect the existing 512-token length stops and propose a separate, small fixed-development comparison with a larger cap and instrumentation for query/cross-encoder truncation. Do not use official MedMCQA validation or JAMA for tuning, do not train, and do not launch a broader benchmark. Clearly separate completed work, observations, uncertainties, proposed next steps and exact artifact paths.
```

### Example launcher invocation after access, environment and GPU checks

This is an example for your own checkout and your own writable output root; it is not a command that was run while preparing this handoff. Verify that your Python environment has PRA/vLLM and the exact model revisions, that GPUs 0/1/2 are assigned and idle, and that localhost port 8400 is free. The helper samples memory and writes `status.txt` with separate launcher and tee results.

```bash
H=/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_NIKHIL_HANDOFF_20261127
cd /path/to/your/PRA-NLP/original_pra
nvidia-smi
ss -ltn '( sport = :8400 )'
# Activate your own checked environment and configure your own model cache first.
export PRA_DIAG_OUTPUT="$PWD/outputs/diagnostics/cumulative_repeat_$(date -u +%Y%m%dT%H%M%SZ)"
test ! -e "$PRA_DIAG_OUTPUT" || { echo 'Output already exists; choose a new one'; exit 1; }
mkdir -p "$(dirname "$PRA_DIAG_OUTPUT")"
export PRA_TRACE_BEAM_CANDIDATES=1
bash scripts/local/inference/profile_beam_local.sh "$H/templates/cumulative_repeat.yaml" "$PRA_DIAG_OUTPUT" 0,1,2
cat "$PRA_DIAG_OUTPUT/status.txt"
```

The template reads `${PRA_DIAG_OUTPUT}` from the environment, and the helper itself creates the final directory. If models cannot be loaded at the pinned revisions or the environment is not suitable, stop before running and record the blocker. `H/PERSONAL_PATHS_INVENTORY.md` inventories historical references to Suhrid's home found in the bundled text files; those references are provenance, not paths Nikhil must execute.

## Progress log

# PRA handoff progress log

### 27 November 2026

- Verified that Nikhil's checkout is clean on main at pilot commit 36324aa8142332a8366bd8d53f75f54e21420144. The local origin/main matches. GitHub DNS resolution prevented a live remote check.
- The default Python lacked PyYAML and FAISS. Switched to original_pra/.venv with its bin directory first on PATH. All 26 offline tests passed and git diff --check passed.
- Verified the pilot questions.jsonl SHA-256 and all eight evidence index and text file hashes against the handoff manifests.
- Found the four pinned inference snapshot directories in /data/nikhildhiman/PRA/outputs/local_setup/hf_cache/hub. All four cached main refs match the pilot revisions. Runtime model loading remains unverified.
- The session exposes no /dev/nvidia devices, nvidia-smi could not communicate with the driver, and ss reported a netlink permission error. The cumulative repeat is pending GPU and port preflight in a GPU-enabled session. Keep the original 512-token cap and seed 123, use a fresh output directory, and compare first-step candidate text and request order with the original cumulative run.

- Host preflight subsequently passed. GPUs 0–2 were idle with 45,495 MiB free each and port 8400 had no listener. Launched the cumulative repeat at 01:53:23 UTC using the handoff template and the verified offline model cache. Run artifacts are under `original_pra/outputs/diagnostics/cumulative_repeat_20261127T015323Z`.
- The repeat exited at startup after 127 seconds (launcher 1, tee 0). The seed readout at `beam.py:157` accessed `LLM.model_config`, which is unavailable in the project's vLLM 0.11.0. The archived pilot environment used vLLM 0.11.2 and PyTorch 2.9.0+cu128. No first-step candidates were produced. Preserve the failed run and retry into a fresh directory once the pilot runtime is available in an isolated environment.
- Compared the checkout with the archived pilot code snapshot. All 34 archived files match byte for byte.
- Installed the four archived package pins in the isolated `original_pra/outputs/diagnostics/pilot-runtime-20261127T015819Z` environment and registered the local PRA CLI there. Dependency checks and all 26 offline tests passed. The original project environment was preserved. The archived pilot lists four package versions, so transitive dependencies were resolved anew and recorded in `package-versions.txt`.
- Completed the 12-question cumulative retry in `original_pra/outputs/diagnostics/cumulative_repeat_20261127T020451Z`. Launcher and tee both returned 0, elapsed time was 274 seconds, resolved seed was 123, and 12 of 12 predictions matched their references. Summary arguments differed from the archived cumulative run only in config path, config name and trace directory.
- First-step candidate texts matched in candidate-index order for all 12 questions, and first-step policy request order matched. Full policy request order diverged (160 requests versus 163). The repeat scored 480 candidates versus 489, generated 36,607 policy tokens versus 35,691, and hit the 512-token cap 18 times versus 14. Sampled GPU peaks on GPUs 0–2 were 23,903 / 2,561 / 23,349 MiB and sampled user-wide RSS peaked at 13.69 GiB. See `repeat_comparison.json` and `compare_repeat.py` in the retry directory.
- Reviewed the archived cap hits. All 56 across the three scoring runs came from development question `22ddcf7b-2a2c-4729-acea-7af093bd7bd6`. Use it with a prespecified non-hit control for the next separate 512-versus-larger-cap diagnostic.
- Completed the fixed two-question cap diagnostic in `original_pra/outputs/diagnostics/token_cap_20261127T021009Z`. Selected the archived cap-hit question and the first pilot question as a non-hit control before launching. Configs differed only in the policy generation cap (512 versus 768). Both runs returned launcher and tee status 0 and answered 2/2 correctly with no missing answers.
- The 512/768 runs had 0/18 length finishes, 87/93 candidates and reward calls, 11/12 searches, 4,106/17,860 generated policy tokens, and elapsed times of 84/121 seconds including startup. All 18 length finishes came from the cap-hit question. Max observed policy prompts were 379/1,166 tokens and max reward prompts were 1,083/2,594, within the 8,192-token contexts on these trajectories. Full finish-reason, prompt-length and resource results are in `cap_comparison.json`.
- The small 512-token run did not reproduce the archived cap hits, and the 768-token run followed a different trajectory. Keep 512 as the reference cap pending stronger evidence from matched generations or repeats. Next, measure query-encoder and cross-encoder truncation.
- Added opt-in retriever profiling in `original_pra/src/pra/utils/retriever.py`. When the existing profiler is enabled, the pinned tokenizers count unpadded lengths including special tokens before the normal truncating model-input call. Profile events contain numeric lengths and counts only. The additional tokenization adds CPU work during profiling. Both pinned tokenizers passed a 512/513-token boundary check, all 26 offline tests passed, and git diff --check passed.
- Ran the two-question 512-token reference configuration with retriever profiling. Launcher and tee returned 0 after 84 seconds and both answers matched their references. The query encoder truncated 0 of 11 inputs (45–384 tokens). The cross-encoder truncated 43 of 220 query–passage pairs (19.5%, 77–600 tokens before truncation). These counts describe the recorded two-question run. See `original_pra/outputs/diagnostics/retriever_lengths_20261127T021425Z/truncation_summary.json`. Next in the handoff order are the overlap and JAMA transformation audits.
- Audited all 1,521 local JAMA records by matching processed IDs to their one-based raw source rows. Answer letters all matched and each processed answer matched the selected option. Two train question strings differed but normalized identically. Option text changed in 12 train and two test rows, including five train correct options. The dev rows matched on the audited fields. Row IDs and changed fields are recorded in `original_pra/outputs/diagnostics/overlap_audit_20261127T021657Z/jama_transformations.json`.
- Compared exact normalized unordered option sets across the 8,965 reward and 8,665 scoring records. Found 230 shared signatures covering 718 cross-split pairs. None shared normalized question text or reached the question trigram Jaccard threshold of 0.6. Shared options alone do not establish a duplicate.
- Scanned 899,616 passages across the four evidence sources for the 12 development pilot questions. No passage contained a complete normalized pilot question. Four passages contained all four normalized option phrases for the same pilot question (generic year durations). No flagged passage matched the audit's explicit answer-letter marker pattern. See `overlap_summary.json` in the audit directory. Semantic paraphrases, other key formats, and corpus-wide option scans beyond the 12 pilot questions remain open. JAMA was used only for the raw/processed audit, and official validation was not loaded.
- Screened a deterministic batch of 24 MedMCQA scoring candidates after excluding known earlier pilot and profile IDs. Used the pinned MedCPT article/query encoders to search all 8,965 reward questions and reranked 10 hits per source from the four evidence indexes. Reviewed the five closest reward questions and five top reranked passages per candidate.
- Excluded five candidates for reward-split overlap. Three were close paraphrases, one reused substantial stem wording, and one asked the inverse of a reward question. The 120 reviewed evidence passages yielded no exact question match, complete option set, or explicit answer-letter marker. This bounded screen can miss overlap beyond the reviewed neighbors or outside the checked key format.
- Froze 19 development IDs, reference and input hashes, model revisions, index hashes, and the pilot search settings in `original_pra/outputs/diagnostics/semantic_screen_20261127/screened_development_manifest.json`. Reference labels came from the same hash-verified development reference file as the pilot. The ordered input is `development_questions.jsonl`, SHA-256 `2fa1a5db09af3222cafa46358498a8655e35d040db16531fb9bbcb0f1712a44a`. Official validation and JAMA were not loaded for this screen. The broader three-method scoring run is pending.

### 19-question paired development comparison

Ran all three methods on the frozen 19-question set in `original_pra/outputs/diagnostics/scoring_19_20261127T022601Z`. Verified the input and evidence hashes, pinned model cache revisions, and resolved settings. All launcher and tee statuses were 0. The config and trace paths and the scoring method were the only resolved argument differences. The run directory preserves the checkout revision, instrumentation patch, package versions, preflight hashes, traces, profiles, and analysis scripts.

| Method | Correct | Unparsed | Candidates / reward calls | Retrieval queries | Generated policy tokens | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cumulative | 15/19 | 0 | 768 | 99 | 53,811 | 295 s |
| Forward discount | 14/19 | 0 | 699 | 93 | 49,684 | 279 s |
| Recency weighted | 15/19 | 0 | 729 | 96 | 55,364 | 305 s |

Cumulative and recency got the same 15 questions right. Forward got 14 of those right. It did not uniquely get any question right. First-step candidate text matched for 18/19 questions between forward and recency and 0/19 for cumulative versus either weighted method. The first candidates are generated before beam scoring, so the independent-run outcome difference cannot be attributed to the formula alone.

Same-pool replay reproduced the survivors in all 288 recorded expansion pools. Cumulative versus forward changed the retained set in 5 pools, cumulative versus recency in 3, and forward versus recency in 8. None of these set changes had an exact cutoff tie. These are expansion events, and replay gives no information about later continuations for pruned paths.

Query-encoder truncation affected 15/99, 17/93 and 20/96 inputs for cumulative, forward and recency, respectively. Cross-encoder truncation affected 1,012/1,980, 841/1,860 and 975/1,920 query–passage pairs. Policy length stops were 0, 0 and 3. No reward requests failed or used parser fallbacks. Sampled peak GPU memory across runs was 23,903 / 2,849 / 23,349 MiB on GPUs 0–2.

See `comparison_summary.json` for aggregate results and `analysis.json` for question-level outcomes and pool-level replay. This is a screened development comparison with one run per method. Official MedMCQA validation and JAMA remain reserved.

### Matched first-step comparison

Added `--capture_first_step` and `--replay_first_step` to beam inference. Capture saves ordered raw completions and stop metadata with hashes of the policy prompts. Replay checks the prompt hash and candidate count and reuses those completions for the first expansion. Subsequent policy calls generate live. Passed all 26 offline tests and focused capture/replay mismatch checks.

Ran a capture and all three scoring methods on the frozen 19 questions in `original_pra/outputs/diagnostics/matched_19_20261127T024845Z`. Both launcher and tee exited 0 for all four jobs. The capture took 77 seconds and produced 57 completions totaling 3,756 tokens. All three methods replayed the same ordered candidates on every question and generated no new first-step tokens. The saved capture hash was verified after all runs.

| Method | Correct | Unparsed | Reward calls | Retrieval queries | Live policy tokens | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cumulative | 16/19 | 0 | 756 | 98 | 52,608 | 292 s |
| Forward discount | 15/19 | 0 | 744 | 98 | 52,031 | 293 s |
| Recency weighted | 15/19 | 0 | 678 | 90 | 49,445 | 272 s |

The weighted methods correctly answered the same 15 questions. Cumulative correctly answered those 15 and one additional question. Across all 57 question-by-method-pair comparisons, the earliest observed difference was a candidate-pool difference at the second expansion. No earlier change in selected survivor set or order was observed. Matching the first step therefore did not isolate the end-to-end accuracy effect of scoring.

Same-pool replay reproduced the survivors in all 286 expansion pools. Cumulative versus forward changed the retained set in 7 pools, cumulative versus recency in 6, and forward versus recency in 11. None of these set changes occurred at an exact cutoff tie. See `comparison_summary.json` and `matched_differences.json` for the aggregate and first-divergence checks.

### Full evaluation preparation

- User authorized evaluation of all 1,521 JAMA questions and the 4,183 official MedMCQA validation questions with all three scoring methods. No additional dataset has been selected.
- Downloaded the pinned MedMCQA validation Parquet and verified SHA-256 `b768a1ea34afc9f80d3106d9b21f80fa8a00ec450a1f6cd641af72ca9e591021`. Validated the 0–3 answer labels and prepared PRA-format inputs in `/data/nikhildhiman/PRA/outputs/local_setup/PRA_FULL_EVALUATION_20261127/inputs`. The combined JAMA input includes train, dev and test, so report the splits individually as well as together.
- This is 17,112 question-method evaluations. Existing inference writes completed trajectory results at the end of a run, so resumable batches and analysis generation remain to be prepared. The prior pilot suggests a multi-day GPU workload. Full runs, tables and plots are pending.

### Full evaluation launch

- Prepared a resumable batch runner and analysis script under `/data/nikhildhiman/PRA/outputs/local_setup/PRA_FULL_EVALUATION_20261127`. The runner verifies input, evidence and model hashes and checkout provenance, locks against concurrent runners, preserves attempts, and skips a batch only after checking status and expected result IDs.
- Ran a two-question smoke check for each of the three methods on both datasets. All six launcher and tee statuses were zero and the analysis script extracted all 12 question-method records. These checks used final evaluation inputs and must be included as provenance, not treated as development tuning.
- Started the full evaluation in 100-question batches. Each batch records full trace, rewards, profile and sampled GPU/CPU metrics. Analysis outputs can be regenerated from successful batches; the aggregate remains incomplete until all expected batches complete.
- Status check: the first 100 JAMA questions completed for cumulative and forward discount, each with launcher and tee status 0. The runner was interrupted during recency weighting, and its orphaned reward server was stopped. The incomplete attempt remains saved. A detached restart exited immediately, so the runner was restarted in an active session with output saved to the shared `runner.log`. It skipped the two completed batches and began a fresh recency attempt. Persistence beyond the active session remains unverified.
- Subsequent status check found 400 completed JAMA question-method evaluations. The prior active session had stopped during the second JAMA batch's forward-discount run and left its reward server orphaned. Preserved that attempt, stopped the orphaned server, and restarted the runner in the `pra_full_eval` tmux session. The runner skipped all four completed batches and began a new forward-discount attempt. Host and session persistence remain to be observed.

### JAMA interim report on 1,300 matched questions — 29 November 2026

- Created and executed `JAMA_1300_comparison.ipynb` and generated a standalone HTML report, 13 CSV tables and 15 figures in both PNG and PDF. Artifacts are in `/data/nikhildhiman/PRA/outputs/local_setup/PRA_FULL_EVALUATION_20261127/report/jama_1300`.
- Verified exactly 1,300 identical question IDs per method and successful output statuses across 39 batches. The cohort includes 1,217 local train rows and 83 dev rows, with no local test rows. Source hashes and paths are frozen in the report's cohort manifest.
- Accuracy was 711/1,300 (54.69%) for cumulative, 730/1,300 (56.15%) for forward discount, and 711/1,300 (54.69%) for recency weighting. All paired bootstrap accuracy intervals included zero.
- Included PRA final-pool average selection, majority and oracle diagnostics, trajectory lengths, candidate reward histories, first-divergence summaries, same-pool replay, parent-linked trajectory examples, and wall-time/GPU/CPU/truncation tables. Checked all notebook cells for errors and verified 609 example ancestry links.
- The PRA paper describes training on MedQA-derived teacher labels. The cumulative path sum is an inference aggregation rather than the supervised training loss. The released checkpoint's precise always-search/selective-search training regime remains unverified. Source https://arxiv.org/html/2604.09482#S4.SS1.
- The evaluation session remains active. The runner schedules MedMCQA validation after all JAMA methods and batches.
- Shared artifacts are readable by other local accounts. Collaborator write/execute access is pending a named account or shared group. Automatic approval review rejected granting broad world permissions to the evaluation tree. Requested the collaborator's username/group to grant narrowly scoped access.

### 30 November 2026 evaluation status

- All 1,521 JAMA questions completed under all three methods. MedMCQA validation completed 900 questions per method, for 7,263 completed question-method evaluations overall.
- The runner exited at a GPU-idle preflight check after the 800–899 MedMCQA batch. At this status check no GPU compute processes remained. Restarted the persistent tmux session and verified the runner is active and skipping completed batches. Full MedMCQA completion and final combined reporting remain pending.
- Added an additional full-JAMA accuracy bar chart to the 1,300-question notebook and HTML report. It uses the now-complete 1,521 matched JAMA questions per method and is clearly labeled as a separate cohort. Accuracy is 828/1,521 (54.44%) cumulative, 844/1,521 (55.49%) forward discount, and 825/1,521 (54.24%) recency weighted. Exported PNG/PDF, CSV and source-hash manifest accompany the chart.
- 1 December 2026 status check found 11,963 completed question-method evaluations. JAMA is complete for all three methods. MedMCQA validation reached 2,500 cumulative, 2,500 forward-discount, and 2,400 recency-weighted questions. The runner stopped at a GPU availability check. No GPU compute processes remained when inspected, so the tmux runner was restarted and verified active. Completed batches are preserved.

### 2 December 2026 evaluation completion

- Verified successful launcher and tee statuses and saved result counts for all 17,112 question-method evaluations. All three methods completed 1,521 JAMA questions and 4,183 official MedMCQA validation questions.
- The final MedMCQA recency-weighted batch completed successfully and the runner exited. The existing notebook remains the 1,300-question interim report with an additional full-JAMA accuracy chart. Final full-dataset comparative reporting remains pending.
