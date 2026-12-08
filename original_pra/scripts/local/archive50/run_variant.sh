#!/bin/bash
set -euo pipefail
mode=${1:?}; root=${2:?}; variant=${3:?}; [[ "$mode" == integration || "$mode" == study ]] && [[ "$root" = /* && ! -e "$root" ]] || exit 2
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd);cd "$repo/original_pra"
export PATH="$repo/.venv/bin:$PATH" PYTHONPATH="$repo/original_pra/src" PYTHONDONTWRITEBYTECODE=1 PRA_ANSWER_POLICY=last_explicit PRA_TRACE_BEAM_CANDIDATES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cache=/data/nikhildhiman/PRA/outputs/local_setup/hf_cache/hub
export PRA_QUERY_MODEL_PATH="$cache/models--ncbi--MedCPT-Query-Encoder/snapshots/d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc" PRA_CROSS_MODEL_PATH="$cache/models--ncbi--MedCPT-Cross-Encoder/snapshots/71caf65d4927987813984f54c284405a13fcca49"
python scripts/local/archive50/prepare_variant.py "$mode" "$root" "$variant"
python scripts/local/study50/preflight.py > "$root/provenance.json"
git -C "$repo" diff --binary > "$root/tracked_changes.patch";git -C "$repo" rev-parse HEAD > "$root/git_head.txt"
tar -czf "$root/code_snapshot.tar.gz" -C "$repo" original_pra/src/pra original_pra/scripts/local/archive50 original_pra/scripts/local/inference original_pra/tests
python -c 'import importlib.metadata as m; print("\n".join(sorted(str(x.metadata["Name"])+"=="+x.version for x in m.distributions())))' > "$root/packages.txt"
nvidia-smi
nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/ /,"",$1);gsub(/ /,"",$2);if($1==0||$1==1||$1==2){n++;if($2<28000)bad=1}}END{if(n!=3||bad)exit 1}'
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]] || { echo 'Active GPU workloads; refusing to interfere' >&2;exit 1; }
python - <<'PY'
import socket
with socket.socket() as s:s.bind(('127.0.0.1',8400))
PY
export PRA_DIAG_OUTPUT="$root/run"
bash scripts/local/inference/profile_beam_local.sh "$root/archive.json" "$root/run" 0,1,2
if [[ "$mode" == integration ]]; then n=2;else n=50;fi
python scripts/local/archive50/verify.py "$root" "$n"
