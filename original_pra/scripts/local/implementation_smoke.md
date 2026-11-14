# PRA-NLP: first-time ARC setup and smoke tests

These instructions target `test_branch` on Virginia Tech ARC. Complete the
installation once per collaborator. In later terminals, source `arc_env.sh`
to activate that installation. Sourcing does not create the environment,
install PRA, download models, or build a retrieval index.

## 1. Access, storage, and clone (login node)

You need an ARC login, access to the `ml4science` account and requested GPU
partition, GitHub access to this repository, and writable home and scratch
storage. Configure your own GitHub SSH authentication before cloning.

Check your ARC storage quota before installing packages or downloading models.
Use ARC's quota reporting tools (`quota -s` where available); `df -h` alone
cannot establish your personal quota. Allow space for a Python environment,
package caches, both 4B checkpoints, and MedCPT models. Keep environments under
`~/Projects`, not in system Python or `/projects/ml4science`.

```bash
mkdir -p "$HOME/Projects/Side_Projects"
cd "$HOME/Projects/Side_Projects"
git clone --branch test_branch git@github.com:NikhilDhiman/PRA-NLP.git
cd PRA-NLP
git status --short --branch
git rev-parse HEAD
cd original_pra
```

For an existing clone, check Git status before switching branches or updating;
do not clone over it. All subsequent commands assume the working directory is
`$HOME/Projects/Side_Projects/PRA-NLP/original_pra`.

The clone includes `data/medqa_4/{train,dev,test}.jsonl`. Checkpoints and FAISS
indices are downloaded or generated separately. The policy and reward tests
do not require an index or a separate dataset download.

## 2. Request a compute allocation

Use login nodes for coordination. Install dependencies, load models, build
indices, and run inference on a compute node. From a login node:

```bash
interact \
    --account=ml4science \
    --partition=a100_normal_q \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=4 \
    --gres=gpu:1 \
    --mem=32G \
    --time=01:00:00
```

Wait for the compute-node shell and keep it open. Initial installation and
downloads may require more time; choose the allocation duration accordingly.
Before any expensive command, check:

```bash
hostname
echo "Slurm job: ${SLURM_JOB_ID:-NONE}"
```

Stop if there is no allocation or the shell is still on a login node. Record
the job ID and hostname. Use `nvidia-smi` to check the allocated GPU.

## 3. Install once (compute node)

The repository specifies Conda and Python 3.12 in `environment.yml`, so use
that specification. `pyproject.toml` requires Python >=3.12, NumPy >=2.2,<2.3,
PyTorch >=2.8, and vLLM >=0.11, among other packages. Let pip resolve the
repository dependencies together: vLLM constrains compatible PyTorch versions.
Do not separately upgrade PyTorch or CUDA packages as a setup shortcut.

Register a personal environment directory under `~/Projects` so the unchanged
`arc_env.sh` can activate `pra_env` by name in future shells. `conda config`
below updates your own Conda configuration. Check `conda env list` first: if
an unrelated `pra_env` already exists, resolve the name conflict before
proceeding rather than overwriting it.

```bash
cd "$HOME/Projects/Side_Projects/PRA-NLP/original_pra"
source /apps/common/software/Miniconda3/24.7.1-0/etc/profile.d/conda.sh
conda env list

mkdir -p "$HOME/Projects/conda-envs"
mkdir -p "/scratch/$USER/pra/conda-pkgs" "/scratch/$USER/pra/pip-cache"
export CONDA_PKGS_DIRS="/scratch/$USER/pra/conda-pkgs"
export PIP_CACHE_DIR="/scratch/$USER/pra/pip-cache"
conda config --append envs_dirs "$HOME/Projects/conda-envs"
conda env create \
    --prefix "$HOME/Projects/conda-envs/pra_env" \
    --file environment.yml

source scripts/arc_env.sh
mkdir -p "$HF_HOME" "$PRA_OUTPUT_ROOT" "$PRA_RETRIEVER_INDEX"
pra_python -m pip install -e ".[training]"
pra_python -m pip check
```

The editable install makes this clone importable as `pra` and installs the
`pra-*` command-line entry points. `[training]` follows the README's full
installation and adds datasets, W&B, and scikit-learn. For inference only,
replace the install command with `pra_python -m pip install -e .`; the smoke
tests do not require the training extra.

The dependency ranges are not a lockfile, so fresh installs may resolve to
different versions. Package metadata in the existing environment inspected for
this guide reports PyTorch 2.13.0 and vLLM 0.30.0. This is an observation, not a
complete environment specification or a fresh compatibility test. The script
selects CUDA/13.0.2, which its comments identify as the toolkit used with the
project installation. Validate your own installation below; these instructions
do not establish reproduction of the paper baseline.

## 4. Activate and verify in every new working terminal

Inside an active compute allocation:

```bash
cd "$HOME/Projects/Side_Projects/PRA-NLP/original_pra"
source scripts/arc_env.sh
hostname
echo "Slurm job: ${SLURM_JOB_ID:-NONE}"
which python
echo "$CONDA_PREFIX"
nvcc --version
nvidia-smi
echo "$HF_HOME"
echo "$PRA_DATA_ROOT"
echo "$PRA_OUTPUT_ROOT"
echo "$PRA_RETRIEVER_INDEX"
pra_python -m pip check
pra_python -c 'import pra, torch, vllm, faiss; print("PRA:", pra.__file__); print("PyTorch:", torch.__version__); print("vLLM:", vllm.__version__); print("PyTorch CUDA:", torch.version.cuda); print("CUDA available:", torch.cuda.is_available())'
command -v pra-retrieve
git rev-parse HEAD
```

Python should belong to your personal `pra_env`, PRA should import from this
clone, and CUDA should be available. PyTorch's CUDA runtime version need not
match the `nvcc` toolkit version string.

`arc_env.sh` initializes ARC Miniconda, activates `pra_env`, loads
`CUDA/13.0.2`, sets `CUDA_HOME`, and defines:

| Setting | Value |
| --- | --- |
| `PRA_DATA_ROOT` | This clone's `original_pra/data` |
| `HF_HOME` | `/scratch/$USER/hf_cache` |
| `PRA_OUTPUT_ROOT` | `/scratch/$USER/pra/outputs` |
| `PRA_RETRIEVER_INDEX` | `/scratch/$USER/pra/faiss_index` |
| `PRA_CONDA_ENV` | `pra_env` |

Use `source scripts/arc_env.sh`, not `bash scripts/arc_env.sh`. Sourcing retains
the activation, variables, and `pra_python` function in your current shell.
`pra_python` applies `LD_LIBRARY_PATH="$CONDA_PREFIX/lib"` only to that Python
command, preserving the project's C++ library workaround without a global
library-path change. Use it for the commands below.

Stop if activation or module loading fails. Scratch data is regenerable and
subject to ARC retention policies. Initial model loads require network access
and enough quota, and download into `HF_HOME`.

## 5. Policy smoke test (one terminal)

With the environment sourced and the allocated GPU free:

```bash
pra_python scripts/local/policy_smoke.py
```

This loads `Qwen/Qwen3-4B-Instruct-2507`. Expect `MODEL RESPONSE:` followed by
an answer that Paris is the capital of France; exact wording may vary. Let the
process exit before starting another GPU smoke test.

## 6. Reward smoke test (two terminals, same allocation)

In terminal 1, after activation:

```bash
pra_python -m vllm.entrypoints.openai.api_server \
    --model process-reward-agents/qwen3-4b-pra-reward-v1.0 \
    --host 127.0.0.1 \
    --port 8400 \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.5 \
    --enforce-eager
```

Wait for `Application startup complete.` Leave this terminal running; the
server will not return to a prompt while serving requests.

Open terminal 2 on a login node, then join the existing allocation. Replace
`YOUR_JOB_ID` with the recorded numeric ID:

```bash
srun --jobid=YOUR_JOB_ID --overlap --ntasks=1 --pty bash
hostname
echo "Slurm job: ${SLURM_JOB_ID:-NONE}"
cd "$HOME/Projects/Side_Projects/PRA-NLP/original_pra"
source scripts/arc_env.sh
```

Confirm that the hostname and allocation match terminal 1. The server binds
to localhost; a client on a login node or another compute node cannot reach
it at `127.0.0.1`.

```bash
curl --max-time 10 -sS -o /dev/null -w 'HTTP %{http_code}\n' \
    http://127.0.0.1:8400/health
curl --max-time 10 -sS http://127.0.0.1:8400/v1/models
pra_python scripts/local/reward_smoke.py --case both --max-tokens 5
pra_python scripts/local/reward_smoke.py --case both --max-tokens 3
```

Expect HTTP 200 and the reward checkpoint ID in `/v1/models`. Inspect the raw
responses, token log probabilities, and parsed scores for both reasoning cases
and token budgets. An HTTP response alone does not verify meaningful reward
scores. This checks scoring with supplied evidence, not retrieval or accuracy.

Press Ctrl+C in terminal 1 to stop the server before another GPU test.

## 7. Retrieval smoke test (optional, one terminal)

The new builder embeds up to 1,000 training questions and options with
`ncbi/MedCPT-Article-Encoder`. Despite the output names `textbooks.index` and
`textbooks_texts.json`, this is a MedQA question index for smoke testing, not
the paper's textbook corpus or full index.

The builder overwrites those filenames if present. Use a separate smoke index
directory to protect any full index. Run inside the compute allocation with
the policy process and reward server stopped:

```bash
cd "$HOME/Projects/Side_Projects/PRA-NLP/original_pra"
source scripts/arc_env.sh
export PRA_RETRIEVER_INDEX="/scratch/$USER/pra/faiss_index_smoke"
mkdir -p "$PRA_RETRIEVER_INDEX"
test -f data/medqa_4/train.jsonl
pra_python -m pra.data.build_medqa_index

cat > /tmp/retrieval_smoke.json <<'EOF'
[
  {
    "question": "Which hormone lowers blood glucose?",
    "options": {"A": "Insulin", "B": "Glucagon"},
    "model_outputs": ["Step 1: Insulin lowers blood glucose, so the answer is A."]
  }
]
EOF

pra_python -m pra.data.retrieve \
    --input /tmp/retrieval_smoke.json \
    --output /tmp/retrieval_smoke_output.json \
    --index_path "$PRA_RETRIEVER_INDEX" \
    --sources textbooks \
    --topk 5 \
    --rerank_topk 2 \
    --workers_per_gpu 1
pra_python -m json.tool /tmp/retrieval_smoke_output.json
```

Retrieval also downloads `ncbi/MedCPT-Query-Encoder` and
`ncbi/MedCPT-Cross-Encoder`. Inspect the output's
`model_outputs_steps[].stepwise_retrievals[].related_docs` for nonempty evidence.
An output file alone does not establish that retrieval succeeded.

The supplied `scripts/local/retrieval_smoke.sh` exercises the same CLI with a
different example. It re-sources `arc_env.sh`, resetting the index path, and
calls `pra-retrieve` without the `pra_python` library workaround. The explicit
commands above retain the separate smoke index and apply that workaround.
Avoid simultaneous runs using the same `/tmp` filenames on the same node.
Re-source `arc_env.sh` afterward to restore the default index path.

## 8. Record results and release resources

Record the Git commit, installed versions (`pra_python -m pip freeze`), commands,
Slurm job ID, hostname, and observed outputs when sharing smoke-test results.
Full experiments additionally need a saved configuration, random seed, dataset
version, checkpoint revision, evaluation protocol, metrics, and W&B run.
These smoke tests alone do not establish baseline reproduction.

Stop servers with Ctrl+C, exit terminal 2's `srun` shell, and cancel only your
own recorded allocation when finished:

```bash
scancel YOUR_JOB_ID
```

Check the repository afterward:

```bash
git status --short --branch
```

Do not commit environments, caches, checkpoints, generated indices, outputs,
or logs. Setup should leave tracked source files unchanged.
