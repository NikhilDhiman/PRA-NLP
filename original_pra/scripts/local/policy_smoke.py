from vllm import LLM, SamplingParams


def main():
    llm = LLM(
        model="Qwen/Qwen3-4B-Instruct-2507",
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=4096,
        max_num_seqs=1,
        gpu_memory_utilization=0.5,
        enforce_eager=True,
    )

    tokenizer = llm.get_tokenizer()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
        tokenize=False,
        add_generation_prompt=True,
    )

    results = llm.generate(
        [prompt],
        SamplingParams(temperature=0.0, max_tokens=64),
    )

    print("\nMODEL RESPONSE:")
    print(results[0].outputs[0].text)


if __name__ == "__main__":
    main()

#steps to run this script:
# Activate the existing Conda environment.
# source /apps/common/software/Miniconda3/24.7.1-0/etc/profile.d/conda.sh
# conda activate pra_env

# # Make the CUDA compiler/toolkit available.
# module load CUDA/13.0.2
# export CUDA_HOME=/apps/common/software/CUDA/13.0.2

# # Reuse downloaded models.
# export HF_HOME="/scratch/$USER/hf_cache"

# # Go to the repository.
# cd /home/suhridd22/Projects/Side_Projects/PRA-NLP/original_pra

# # Run policy inference with Conda's C++ libraries prioritized.
# env LD_LIBRARY_PATH="$CONDA_PREFIX/lib" \
#     python -u scripts/local/policy_smoke.py