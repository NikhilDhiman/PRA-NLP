# Source this file: source scripts/arc_env.sh

# Initialize Conda and activate the project's existing environment.
source /apps/common/software/Miniconda3/24.7.1-0/etc/profile.d/conda.sh \
    || return 1

conda activate pra_env || return 1

# Select the toolkit tested with this project's PyTorch/vLLM installation.
module load CUDA/13.0.2 || return 1
export CUDA_HOME=/apps/common/software/CUDA/13.0.2

# Locate the repository from this script's location.
export PRA_DATA_ROOT="$(
    cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd
)/data"

# Cache and output locations.
export HF_HOME="/scratch/$USER/hf_cache"
export PRA_OUTPUT_ROOT="/scratch/$USER/pra/outputs"
export PRA_RETRIEVER_INDEX="/scratch/$USER/pra/faiss_index"
export PRA_CONDA_ENV=pra_env

# Apply the tested C++ library workaround only to PRA Python commands.
pra_python() {
    env LD_LIBRARY_PATH="$CONDA_PREFIX/lib" python "$@"
}
