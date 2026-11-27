import math
import requests
import time
from pra.utils import profile


def call_mu_phi(messages, tokenizer, reward_model_path, reward_model_url, mu_phi_params):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    payload = {"model": reward_model_path, "prompt": prompt, **mu_phi_params}
    started = time.monotonic()
    try:
        resp = requests.post(reward_model_url, json=payload)
        resp.raise_for_status()
        result = resp.json()
        choice = result["choices"][0]
    except Exception:
        profile.record("reward_request", status="error", elapsed_seconds=time.monotonic()-started)
        raise
    if profile.enabled():
        profile.record("reward_request", status="ok", elapsed_seconds=time.monotonic()-started, prompt_tokens_local=len(tokenizer(prompt, add_special_tokens=False)["input_ids"]), usage=result.get("usage"))
    choice["_prompt"] = prompt
    return choice


def parse_mu_phi_output(output):
    """Parse reward model output to extract quality and dependency scores.

    Returns a dict with ``hat_r_qual`` and ``hat_r_dep`` floats. When per-token
    logprobs are available for "0"/"1", they're converted to a calibrated
    probability of "1"; otherwise the raw decoded "q,d" string is used.
    """
    text = output["text"] or ""
    raw_parse_failed = False
    try:
        parts = [float(x.strip()) for x in text.split(",")][:2]
        r_qual_raw, r_dep_raw = (parts + [0.0, 0.0])[:2]
    except ValueError:
        raw_parse_failed = True
        r_qual_raw, r_dep_raw = 0.0, 0.0

    logprobs = output["logprobs"]
    tokens = logprobs["tokens"]
    top_logprobs = logprobs["top_logprobs"]

    probs = []
    missing_top_alternatives = 0
    for tok, top in zip(tokens, top_logprobs):
        if tok.strip() not in ("0", "1"):
            continue
        alternatives = {t.strip() for t in (top or {})}
        if not {"0", "1"}.issubset(alternatives):
            missing_top_alternatives += 1
        p1 = p0 = math.exp(-100)
        for t, lp in (top or {}).items():
            if t.strip() == "1":
                p1 = math.exp(lp)
            elif t.strip() == "0":
                p0 = math.exp(lp)
        probs.append(p1 / (p1 + p0) if p1 + p0 > 0 else 0.0)
        if len(probs) == 2:
            break

    profile.record("reward_parse", binary_positions=len(probs), raw_parse_failed=raw_parse_failed, quality_fallback=not probs, dependency_fallback=len(probs) < 2, missing_top_alternatives=missing_top_alternatives)
    return {
        "hat_r_qual": probs[0] if probs else r_qual_raw,
        "hat_r_dep": probs[1] if len(probs) > 1 else r_dep_raw,
    }
