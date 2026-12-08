import hashlib
import time
from types import SimpleNamespace
from vllm import SamplingParams
from pra.utils import profile

from pra.utils.types import Action, Config


def _first_step_outputs(prompt_info, outputs, records, candidate_count, replay):
    normalized = []
    for position, (trace, beam_idx, prompt) in enumerate(prompt_info):
        key = f"{trace.j}:{beam_idx}"
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if replay:
            record = records[key]
            if record["prompt_sha256"] != digest or len(record["completions"]) != candidate_count:
                raise ValueError(f"First-step replay does not match policy request {key}")
            normalized.append(SimpleNamespace(
                prompt_token_ids=record["prompt_token_ids"],
                outputs=[SimpleNamespace(**c) for c in record["completions"]],
            ))
        else:
            output = outputs[position]
            if len(output.outputs) != candidate_count:
                raise ValueError(f"Unexpected first-step completion count for policy request {key}")
            records[key] = {
                "prompt_sha256": digest,
                "prompt_token_ids": output.prompt_token_ids,
                "completions": [
                    dict(text=c.text, token_ids=list(c.token_ids),
                         finish_reason=c.finish_reason, stop_reason=c.stop_reason)
                    for c in output.outputs
                ],
            }
    return normalized if replay else outputs


def run_reason_beam(traces: list, pi_theta, config: Config, args, *, first_step=None) -> tuple:
    """Handle REASON action for beam search mode."""
    if not traces:
        return [], []

    all_updated, all_done = [], []

    step_dist: dict[int, int] = {}
    for t in traces:
        step_dist[t.i] = step_dist.get(t.i, 0) + 1
    total_beams = sum(len(t.get_active_beams()) for t in traces)
    dist_str = " ".join(f"s{k}:{v}" for k, v in sorted(step_dist.items()))
    print(f"  [Beam Reason] {len(traces)} traces, {total_beams} active beams | {dist_str}")

    step_groups: dict[int, list] = {}
    for t in traces:
        step_groups.setdefault(t.i, []).append(t)

    for step_idx, group_traces in step_groups.items():
        next_step_num = step_idx + 2

        is_last_step = args.kmax_no_stop and config.K_max is not None and step_idx + 1 >= config.K_max
        if is_last_step:
            stop_seqs = []
        else:
            stop_seqs = [
                f"\nStep {next_step_num}:",
                f"\nStep_{next_step_num}:",
                f"\n\nStep {next_step_num}:",
                f"\n\nStep_{next_step_num}:",
            ]

        n_candidates = config.get_beam_candidates(step_idx)

        prompt_info = []  # (trace, beam_idx, prompt)
        for trace in group_traces:
            active_beams = trace.get_active_beams()
            if not active_beams:
                trace.action = Action.DONE
                all_done.append(trace)
                continue
            for beam_idx in active_beams:
                prompt = trace.build_pi_theta_prompt(beam_idx)
                prompt_info.append((trace, beam_idx, prompt))

        if not prompt_info:
            continue

        params = SamplingParams(
            max_tokens=args.pi_theta_max_tokens,
            n=n_candidates,
            temperature=args.pi_theta_temperature,
            top_p=args.pi_theta_top_p,
            top_k=args.pi_theta_top_k,
            stop=stop_seqs,
            repetition_penalty=args.repetition_penalty,
            include_stop_str_in_output=True,
        )

        prompts = [p for _, _, p in prompt_info]
        use_first_step = step_idx == 0 and first_step is not None
        replay = use_first_step and bool(args.replay_first_step)
        started = time.monotonic()
        if profile.enabled():
            for trace, beam_idx, _ in prompt_info:
                profile.record("policy_start", question=trace.j, step=step_idx, parent=beam_idx)
        try:
            outputs = None if replay else pi_theta.generate(prompts=prompts, sampling_params=params)
            if use_first_step:
                outputs = _first_step_outputs(prompt_info, outputs, first_step, n_candidates, replay)
        except Exception:
            profile.record("policy_batch", status="error", prompts=len(prompts), elapsed_seconds=time.monotonic()-started)
            raise
        profile.record("policy_batch", status="ok", prompts=len(prompts), replayed=replay, elapsed_seconds=time.monotonic()-started)

        trace_candidates: dict[int, list] = {id(t): [] for t in group_traces}

        for (trace, beam_idx, _prompt), out in zip(prompt_info, outputs):
            beam = trace.beams[beam_idx]
            if profile.enabled():
                profile.record("policy_prompt", question=trace.j, question_id=trace.q_dict.get("id"), step=step_idx, parent=beam_idx, prompt=_prompt, prompt_tokens=len(out.prompt_token_ids) if out.prompt_token_ids is not None else None)
            for completion in out.outputs:
                if profile.enabled():
                    profile.record("policy_candidate", question=trace.j, step=step_idx, parent=beam_idx, generated_tokens=0 if replay else len(completion.token_ids), replayed_tokens=len(completion.token_ids) if replay else 0, finish_reason=completion.finish_reason, stop_reason=completion.stop_reason)
                candidate_index = len(trace_candidates[id(trace)])
                raw_text = completion.text
                if beam["pending_step_header"]:
                    raw_text = beam["pending_step_header"] + raw_text

                cleaned, pending_header = trace.extract_step(raw_text, beam_idx)
                profile.record("step_extraction", question=trace.j, question_id=trace.q_dict.get("id"), step=step_idx,
                               parent=beam_idx, candidate_index=candidate_index,
                               completion_text=completion.text, extraction_input=raw_text,
                               stored_step=cleaned, pending_header=pending_header,
                               finish_reason=completion.finish_reason, stop_reason=completion.stop_reason)
                reached_eos = (completion.finish_reason == "stop" and completion.stop_reason is None)
                trace_candidates[id(trace)].append((beam_idx, cleaned, pending_header, reached_eos))

        for trace in group_traces:
            if trace.action == Action.DONE:
                continue
            candidates = trace_candidates[id(trace)]
            if candidates:
                trace.pending_candidates = candidates
                trace.action = Action.REWARD
                all_updated.append(trace)
            else:
                trace.action = Action.DONE
                all_done.append(trace)

    return all_updated, all_done
