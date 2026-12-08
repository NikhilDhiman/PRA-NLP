# PRA exploratory experiment record — 8 December 2026

All conditions use the same 50-question train-derived MedMCQA exploratory cohort. It was previously inspected and reused; it is not a held-out confirmation set. Same seeds do not guarantee identical candidate pools. Reward scores do not establish medical correctness.

- Original E0/E1/E2 run: `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA50_STUDY_20261205T184744Z`; results `analysis_20261205/RESULTS.md`. E0 32/50, E1 31/50, E2 31/50.
- Wider-beam and self-consistency follow-up: `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA50_FOLLOWUP_STUDY_20261205T214800Z`; results `analysis_20261205/RESULTS.md`. E1-wide 32/50, E2-wide 34/50, three-sample E0 self-consistency 31/50. B and b both changed, so their separate contributions are not identified. These were not compute-matched comparisons.
- Archive integration: `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_ARCHIVE_INTEGRATION_20261208T000000Z`, passed two-question launcher/tee, archive finalist, trace and cleanup checks.
- Archive 50-question run: `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_ARCHIVE_STUDY_20261208T000000Z` — completed and verified; see results below.
- Archive same-pool clipping replay, live E3 clipped scoring, and archive without evidence — completed and verified; see results below.

Protocol: E2-wide legacy is the saved comparator. Archive changes only completed-path policy; any trace-only metadata changes are documented. Clipping bounds [0.05,0.95] are fixed exploratory values, not tuned on the cohort. The no-evidence condition must explicitly bypass retrieval and provide empty evidence to reward. Pending conditions and results will be updated only after successful checks.

## Completed archive and replay

The archive study completed and passed verification: 32/50 correct, zero unparsed. All 50 questions had parsable archived paths and selected from archive. The independent same-pool audit is `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_ARCHIVE_STUDY_20261208T000000Z/replay_audit/`. It reconstructed raw scores and survivor sets in all 250 pools. Across 3,284 candidate quality rewards, 821 were below 0.05 and 1,577 above 0.95; none was nonfinite or outside [0,1]. No quality or dependency fallback was recorded. Clipping changed survivor sets in 93 pools, including 85 with exact clipped boundary ties; 116 pools had clipped boundary ties overall. These are same-pool results, not live E3 accuracy.

The parser's decoded numeric fallback is not range- or finiteness-checked in the baseline. The opt-in E3 clamps every finite raw quality value, preserves raw values and clipped contributions, and aborts with an explicit profile event on nonfinite quality; baseline parser and dependency scores are unchanged. E3 integration `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_CLIPPED_INTEGRATION_20261208T000000Z` passed; 108 candidate scores/survivors and both final selections were independently reconstructed. E3 full run `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_CLIPPED_STUDY_20261208T000000Z` completed and is summarized below.

The full E3 run completed and passed its verifier at `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_CLIPPED_STUDY_20261208T000000Z`. An independent check reproduced all 3,588 candidate clipped scores and survivor rankings and all 50 final eligible-pool selections; 976 candidate rewards were clipped at the lower bound and 1,613 at the upper bound. Accuracy and paired outcomes are reported in the completed common analysis below.

The explicit no-evidence opt-in bypasses retriever initialization and search, sets empty evidence before the normal reward scoring pathway, and logs each reward prompt. No evidence is supplied to the policy or reward, and no threshold is guessed. Offline tests check the bypass, empty document section, trace flag and unchanged default. Its two-question integration at `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_NO_EVIDENCE_INTEGRATION_20261208T000000Z` and full study both completed and passed verification.

## Completed 50-question ablations

All three new 50-question conditions completed with zero launcher and tee errors and passed ID/reference, resolved-configuration, trace and cleanup verification. Archive and E3 final selections were independently checked; E3's 3,588 candidate scores/rankings and 50 final selections reproduced. The no-evidence run `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_NO_EVIDENCE_STUDY_20261208T000000Z` had 3,316 reward requests and 3,316 logged empty-evidence prompts, with no retrieval or reranker events.

| Condition | Correct/50 | Unparsed | Policy tokens | Reward calls | Retrieval queries |
|---|---:|---:|---:|---:|---:|
| Saved E2-wide legacy | 34 | 0 | 227,504 | 3,364 | 256 |
| E2-wide archive | 32 | 0 | 221,825 | 3,284 | 250 |
| Archive + clipped cumulative | 31 | 0 | 251,457 | 3,588 | 270 |
| Archive + no evidence | 32 | 0 | 210,617 | 3,316 | 0 |

Matched first-only/second-only correctness: legacy/archive 3/1, archive/clipped 3/2, archive/no-evidence 4/4. The corresponding paired bootstrap 95% intervals for second-minus-first accuracy are [-12,+4], [-10,+6] and [-12,+12] percentage points (20,000 question resamples, seed 20261208). These exploratory intervals include zero. All 50 archive-reference final selections were from the archive, with an eligible archived path on every question.

The comprehensive report and plots are in `/data/nikhildhiman/PRA/outputs/local_setup/suhrid_outputs/PRA_ARCHIVE_COMPARISON_20261208/`; the same-pool replay is in the archive study's `replay_audit/`. The no-evidence reward prompt omits the document section while preserving the original evaluator system instruction, which still refers generally to documents. Model checkpoints, indexes, seed, 50 IDs, order, parser and E2 prompt remained fixed. B and b did not change in this block. Independent generation can produce different candidate pools; no individual change is assumed to be caused by a previously observed discarded path. Retrieval truncation and parser observations are detailed in the report. No training, index rebuild, commit or push was performed.
