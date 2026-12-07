"""Policy-only inference: the PRA policy answers each question unaided.

No reward model, no retrieval, no beam search. Each question gets the same chat
prompt that beam search gives the policy (PI_THETA_INSTRUCTION + question and
options), and the policy writes its full step-by-step solution in one
generation using PRA's sampling settings. The output is then split into steps
on "Step N:" headers and the answer is read from the last step, as beam search
grades its beams.

Per question we record the predicted answer and the number of reasoning steps
(the final answer step included), both uncapped and capped at K_max as
beam search would.

Outputs, under <output_dir>/<config_name>_<timestamp>[_job<id>]/:
    run_config.json                 resolved settings + exact system prompt
    summary.json                    per-dataset summaries
    <dataset>/results.jsonl         one row per question
    <dataset>/summary.json          accuracy, step-count distribution, format stats

Example:
    pra-policy --config configs/inference/policy_only_qwen3_4b.yaml
    pra-policy --config configs/inference/policy_only_qwen3_4b.yaml --limit 5
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

from pra.utils.args import parse_with_config
from pra.utils.prompts import ANSWER_PATTERN, PI_THETA_INSTRUCTION, build_pi_theta_messages
from pra.utils.scoring import extract_predicted_answer, get_correct_answer_letter

# A step header at the start of a line, the same boundary beam search stops on
# ("\nStep N:"). Mid-sentence mentions such as "as noted in Step 2:" are not
# boundaries. Markdown decoration ("**Step 2:**", "### Step 2:") is tolerated.
STEP_HEADER = re.compile(
    r"^[ \t>#*_]*Step(?:\s+|_)(\d+)\s*\**\s*:",
    re.IGNORECASE | re.MULTILINE,
)


# --------------------------------------------------------------------------
# Parsing (no vLLM needed)
# --------------------------------------------------------------------------

def split_steps(text: str) -> dict:
    """Split a completion into steps on line-initial "Step N:" headers.

    Each step runs from its header to the next header (or the end of the text),
    so a final "the answer is (X)" belongs to the step it was written in.
    Text before the first header is kept as ``preamble`` and is not a step.
    With no headers at all the whole text counts as one step.
    """
    headers = list(STEP_HEADER.finditer(text))
    if not headers:
        body = text.strip()
        return {"preamble": "", "steps": [body] if body else [], "step_numbers": [],
                "has_step_headers": False}
    steps = []
    for i, m in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        steps.append(text[m.start():end].strip())
    return {
        "preamble": text[: headers[0].start()].strip(),
        "steps": steps,
        "step_numbers": [int(m.group(1)) for m in headers],
        "has_step_headers": True,
    }


def last_answer_anywhere(text: str) -> Optional[str]:
    """Letter from the last "the answer is (X)" anywhere in the text."""
    matches = ANSWER_PATTERN.findall(text)
    return matches[-1].upper() if matches else None


def answer_step_index(steps: list[str]) -> Optional[int]:
    """1-based index of the last step containing "the answer is (X)", if any."""
    for i in range(len(steps) - 1, -1, -1):
        if ANSWER_PATTERN.search(steps[i]):
            return i + 1
    return None


def analyze_completion(text: str, k_max: Optional[int]) -> dict:
    parsed = split_steps(text)
    steps = parsed["steps"]
    nums = parsed["step_numbers"]
    num_steps = len(steps)
    return {
        "num_steps": num_steps,
        "num_steps_capped": min(num_steps, k_max) if k_max else num_steps,
        "exceeds_k_max": bool(k_max) and num_steps > k_max,
        "step_numbers": nums,
        # Headers present and numbered 1, 2, ..., n with no gaps or repeats.
        "format_ok": parsed["has_step_headers"] and nums == list(range(1, len(nums) + 1)),
        "pred": extract_predicted_answer(steps),  # last step only, as beam grading
        "pred_fallback": last_answer_anywhere(text),
        "answer_step": answer_step_index(steps),
        "preamble": parsed["preamble"],
        "steps": steps,
    }


def summarize(rows: list[dict], k_max: Optional[int]) -> dict:
    n = len(rows)

    def frac(key):
        return round(sum(bool(r[key]) for r in rows) / n, 4) if n else 0.0

    def dist(key):
        vals = [r[key] for r in rows]
        if not vals:
            return {}
        return {
            "mean": round(statistics.mean(vals), 3),
            "median": statistics.median(vals),
            "min": min(vals),
            "max": max(vals),
            "histogram": {str(k): v for k, v in sorted(Counter(vals).items())},
        }

    correct = sum(r["correct"] for r in rows)
    correct_fb = sum(r["correct_with_fallback"] for r in rows)
    return {
        "n": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "accuracy_with_fallback": round(correct_fb / n, 4) if n else 0.0,
        "unparsable_rate": round(sum(r["pred"] is None for r in rows) / n, 4) if n else 0.0,
        "unparsable_with_fallback_rate": (
            round(sum(r["pred_fallback"] is None for r in rows) / n, 4) if n else 0.0),
        "format_ok_rate": frac("format_ok"),
        "truncated_rate": frac("truncated"),
        "exceeds_k_max_rate": frac("exceeds_k_max"),
        "k_max": k_max,
        "num_steps": dist("num_steps"),
        "num_steps_capped": dist("num_steps_capped"),
        "output_tokens": dist("n_output_tokens"),
        "pred_distribution": dict(Counter(str(r["pred"]) for r in rows)),
    }


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def dataset_name(path: Path) -> str:
    """e.g. data/medmcqa/test_subset200.jsonl -> medmcqa_test_subset200."""
    stem = path.stem
    parent = path.parent.name
    return stem if stem.startswith(parent) else f"{parent}_{stem}"


def load_source_indices(path: Path, n_rows: int) -> list:
    """Row indices into the full dataset, from the select_subset manifest if present."""
    manifest = path.with_name(path.stem + "_manifest.csv")
    if not manifest.exists():
        return [None] * n_rows
    with manifest.open() as f:
        idx = [int(r["source_index"]) for r in csv.DictReader(f)]
    if len(idx) != n_rows:
        print(f"[WARN] {manifest} has {len(idx)} rows but {path} has {n_rows}; ignoring manifest")
        return [None] * n_rows
    return idx


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the PRA policy alone on question sets.")
    p.add_argument("--config", type=str, help="YAML file whose keys are used as defaults.")
    p.add_argument("--config_name", type=str, default="policy_only")
    p.add_argument("--input_jsonl_paths", nargs="+", help="One or more question JSONL files.")
    p.add_argument("--output_dir", type=str, help="Parent dir for the run's output folder.")
    p.add_argument("--policy_model_path", type=str)
    p.add_argument("--visible_gpus", type=str, default=None,
                   help="Sets CUDA_VISIBLE_DEVICES if not already set (e.g. under SLURM).")
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--max_model_len", type=int, default=16384,
                   help="Prompt + output token budget per sequence.")
    p.add_argument("--pi_theta_max_tokens", type=int)
    p.add_argument("--pi_theta_temperature", type=float)
    p.add_argument("--pi_theta_top_p", type=float)
    p.add_argument("--pi_theta_top_k", type=int)
    p.add_argument("--repetition_penalty", type=float)
    p.add_argument("--K_max", type=int, default=10,
                   help="Only used to report the capped step count; generation is not capped.")
    p.add_argument("--seed", type=int, default=0,
                   help="Question i is sampled with seed + i, so runs are reproducible.")
    p.add_argument("--limit", type=int, default=None,
                   help="Only run the first N questions of each file (smoke tests).")
    return parse_with_config(
        p, argv,
        required=("input_jsonl_paths", "output_dir", "policy_model_path", "pi_theta_max_tokens",
                  "pi_theta_temperature", "pi_theta_top_p", "pi_theta_top_k", "repetition_penalty"),
    )


def make_run_dir(args) -> Path:
    name = f"{args.config_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        name += f"_job{job}"
    run_dir = Path(args.output_dir) / name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def run_dataset(path: Path, llm, tokenizer, args, run_dir: Path) -> dict:
    from vllm import SamplingParams

    name = dataset_name(path)
    items = load_jsonl(path)
    source_idx = load_source_indices(path, len(items))
    if args.limit is not None:
        items, source_idx = items[: args.limit], source_idx[: args.limit]
    print(f"\n[INFO] {name}: {len(items)} questions from {path}")

    messages = [build_pi_theta_messages(it) for it in items]
    prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
               for m in messages]

    # Fail before generation, not halfway through, if a prompt leaves no room to answer.
    prompt_lens = [len(tokenizer(p, add_special_tokens=False).input_ids) for p in prompts]
    too_long = [i for i, n in enumerate(prompt_lens) if n + args.pi_theta_max_tokens > args.max_model_len]
    if too_long:
        raise ValueError(
            f"{len(too_long)} prompt(s) in {name} exceed max_model_len={args.max_model_len} once "
            f"pi_theta_max_tokens={args.pi_theta_max_tokens} is added (longest prompt "
            f"{max(prompt_lens)} tokens). Raise --max_model_len."
        )
    print(f"[INFO] prompt tokens: max {max(prompt_lens)}, mean {statistics.mean(prompt_lens):.0f}")

    # PRA's policy sampling settings; no stop sequences, so the policy writes as many steps as it likes.
    params = [
        SamplingParams(
            n=1,
            max_tokens=args.pi_theta_max_tokens,
            temperature=args.pi_theta_temperature,
            top_p=args.pi_theta_top_p,
            top_k=args.pi_theta_top_k,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed + i,
        )
        for i in range(len(prompts))
    ]
    outputs = llm.generate(prompts, params)

    rows = []
    for i, (item, out) in enumerate(zip(items, outputs)):
        comp = out.outputs[0]
        gt = get_correct_answer_letter(item["answer_idx"])
        a = analyze_completion(comp.text, args.K_max)
        rows.append({
            "dataset": name,
            "row": i,
            "source_index": source_idx[i],
            "question": item["question"],
            "options": item["options"],
            "gt": gt,
            "pred": a["pred"],
            "pred_fallback": a["pred_fallback"],
            "correct": a["pred"] == gt,
            "correct_with_fallback": (a["pred"] or a["pred_fallback"]) == gt,
            "num_steps": a["num_steps"],
            "num_steps_capped": a["num_steps_capped"],
            "exceeds_k_max": a["exceeds_k_max"],
            "answer_step": a["answer_step"],
            "step_numbers": a["step_numbers"],
            "format_ok": a["format_ok"],
            "truncated": comp.finish_reason == "length",
            "finish_reason": comp.finish_reason,
            "n_prompt_tokens": prompt_lens[i],
            "n_output_tokens": len(comp.token_ids),
            "preamble": a["preamble"],
            "steps": a["steps"],
            "raw_output": comp.text,
        })

    out_dir = run_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"dataset": name, "input_jsonl_path": str(path), **summarize(rows, args.K_max)}
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    s = summary
    print(
        f"[DONE] {name}: acc {s['accuracy']:.3f} (with fallback {s['accuracy_with_fallback']:.3f}) | "
        f"steps mean {s['num_steps'].get('mean')} median {s['num_steps'].get('median')} "
        f"max {s['num_steps'].get('max')} | >K_max {s['exceeds_k_max_rate']:.1%} | "
        f"unparsable {s['unparsable_rate']:.1%} | format ok {s['format_ok_rate']:.1%} | "
        f"truncated {s['truncated_rate']:.1%}"
    )
    print(f"       steps histogram: {s['num_steps'].get('histogram')}")
    print(f"       -> {out_dir}")
    return summary


def main(args: argparse.Namespace) -> None:
    if args.visible_gpus and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_gpus

    paths = [Path(p) for p in args.input_jsonl_paths]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"input file(s) not found: {missing}")
    names = [dataset_name(p) for p in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"input files map to duplicate dataset names: {names}")

    run_dir = make_run_dir(args)
    with (run_dir / "run_config.json").open("w") as f:
        json.dump({**vars(args), "system_prompt": PI_THETA_INSTRUCTION,
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID")}, f, indent=2)
    print(f"[INFO] run dir: {run_dir}")

    from vllm import LLM

    # Same engine settings as pra-beam, plus a bounded context so KV-cache sizing is sane.
    llm = LLM(
        model=args.policy_model_path,
        dtype="bfloat16",
        tokenizer=args.policy_model_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        seed=args.seed,
    )
    tokenizer = llm.get_tokenizer()

    summaries = [run_dataset(p, llm, tokenizer, args, run_dir) for p in paths]
    with (run_dir / "summary.json").open("w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\n[DONE] all outputs in {run_dir}")


def main_cli() -> None:
    main(parse_args())


if __name__ == "__main__":
    main_cli()
