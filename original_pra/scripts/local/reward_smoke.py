"""Test PRA reward scoring using manually supplied evidence."""

import argparse

import requests
from transformers import AutoTokenizer

from pra.utils.prompts import MU_PHI_SYSTEM
from pra.utils.reward_model import parse_mu_phi_output


MODEL = "process-reward-agents/qwen3-4b-pra-reward-v1.0"

# Keep the evidence and question fixed; change only the reasoning step.
QUESTION_AND_EVIDENCE = """=== DOCUMENTS ===
Doc 1: Insulin lowers blood glucose.

=== QUESTION ===
Which hormone lowers blood glucose?
(A): Insulin
(B): Glucagon

=== REASONING SOLUTION ===
"""

STEPS = {
    "correct": (
        "Step 1: The provided document states that insulin lowers "
        "blood glucose, so the answer is (A)."
    ),
    "incorrect": (
        "Step 1: The provided document states that glucagon lowers "
        "blood glucose, so the answer is (B)."
    ),
}


def score_step(tokenizer, case, url, max_tokens, show_prompt):
    messages = [
        {"role": "system", "content": MU_PHI_SYSTEM},
        {
            "role": "user",
            "content": QUESTION_AND_EVIDENCE + STEPS[case],
        },
    ]

    # This formats messages exactly as PRA's request helper does.
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    if show_prompt:
        print("\nFORMATTED PROMPT:\n", prompt)

    # The server already holds the model; this client loads no model weights.
    response = requests.post(
        url,
        json={
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": 20,
        },
        timeout=120,
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]

    print(f"\nCASE: {case}")
    print("Reasoning:", STEPS[case])
    print("Raw response:", repr(choice["text"]))
    print("Finish reason:", choice.get("finish_reason"))
    print("Tokens:", choice["logprobs"]["tokens"])
    print("Token logprobs:", choice["logprobs"]["token_logprobs"])
    print("Parsed scores:", parse_mu_phi_output(choice))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=["correct", "incorrect", "both"],
        default="both",
    )
    parser.add_argument("--max-tokens", type=int, default=5)
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8400/v1/completions",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    cases = ["correct", "incorrect"] if args.case == "both" else [args.case]

    for case in cases:
        score_step(
            tokenizer,
            case,
            args.url,
            args.max_tokens,
            args.show_prompt,
        )


if __name__ == "__main__":
    main()

#run this as follows:
# source activate /home/suhridd22/.conda/envs/pra_env
# export HF_HOME="/scratch/$USER/hf_cache"

# cd /home/suhridd22/Projects/Side_Projects/PRA-NLP/original_pra

# env LD_LIBRARY_PATH="$CONDA_PREFIX/lib" \
#     python scripts/local/reward_smoke.py --case both --max-tokens 3
# ____________________________________________________________________
# #Might change the max tokens to 3