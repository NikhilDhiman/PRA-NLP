#!/usr/bin/env bash
set -euo pipefail
mode=${1:?integration or study required}
runroot=${2:?fresh absolute output directory required}
[[ "$mode" == integration || "$mode" == study ]] || exit 2
[[ "$runroot" = /* && ! -e "$runroot" ]] || { echo 'Require fresh absolute run directory' >&2; exit 2; }
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
cd "$repo/original_pra"
export PATH="$repo/.venv/bin:$PATH" PYTHONPATH="$repo/original_pra/src" PYTHONDONTWRITEBYTECODE=1
export PRA_ANSWER_POLICY=last_explicit PRA_TRACE_BEAM_CANDIDATES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cache=/data/nikhildhiman/PRA/outputs/local_setup/hf_cache/hub
export PRA_QUERY_MODEL_PATH="$cache/models--ncbi--MedCPT-Query-Encoder/snapshots/d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc"
export PRA_CROSS_MODEL_PATH="$cache/models--ncbi--MedCPT-Cross-Encoder/snapshots/71caf65d4927987813984f54c284405a13fcca49"
policy="$cache/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
python scripts/local/study50/prepare.py "$mode" "$runroot"
python scripts/local/study50/preflight.py > "$runroot/provenance.json"
python -m pip freeze > "$runroot/packages.txt" 2>&1 || python -c 'import importlib.metadata as m; print("\n".join(sorted(str(x.metadata["Name"])+"=="+x.version for x in m.distributions())))' > "$runroot/packages.txt"
git -C "$repo" diff --binary > "$runroot/tracked_changes.patch"
git -C "$repo" rev-parse HEAD > "$runroot/git_head.txt"
tar -czf "$runroot/code_snapshot.tar.gz" -C "$repo" original_pra/src/pra original_pra/scripts/local/study50 original_pra/scripts/local/inference original_pra/tests
# Stop if any GPU has active compute; never interfere with another workload.
preflight_gpu() {
 nvidia-smi
 nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==0 || $1==1 || $1==2) {n++; if ($2<28000) bad=1}} END {if(n!=3 || bad) exit 1}' || { echo 'GPUs 0,1,2 need at least 28000 MiB free each' >&2; return 1; }
 [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]] || { echo 'GPU compute process active; stop' >&2; return 1; }
 python - <<'PY'
import socket
with socket.socket() as s:s.bind(('127.0.0.1',8400))
PY
}
preflight_gpu
mkdir "$runroot/E0"
nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu --format=csv -l 1 > "$runroot/E0/gpu_samples.csv" 2> "$runroot/E0/gpu_sampler.log" & sampler=$!
(while :; do date -u +%FT%TZ; ps -u "$(id -u)" -o rss= | awk '{sum+=$1; if ($1>max) max=$1} END {print sum, max}'; sleep 1; done) > "$runroot/E0/cpu_user_rss_samples.txt" & cpu_sampler=$!
cleanup_samplers() { kill "$sampler" "$cpu_sampler" 2>/dev/null || true; wait "$sampler" "$cpu_sampler" 2>/dev/null || true; }
trap cleanup_samplers EXIT
start=$(date +%s)
set +e
CUDA_VISIBLE_DEVICES=0 python scripts/local/study50/policy_only.py --input "$runroot/input.jsonl" --output "$runroot/E0/results" --model "$policy" 2>&1 | tee "$runroot/E0/launcher.log"
status=("${PIPESTATUS[@]}")
set -e
printf 'launcher=%s\ntee=%s\nelapsed_seconds=%s\n' "${status[0]}" "${status[1]}" "$(( $(date +%s) - start ))" > "$runroot/E0/status.txt"
cleanup_samplers; trap - EXIT
[[ ${status[0]} == 0 && ${status[1]} == 0 ]] || exit 1
for cond in E1 E2; do
 preflight_gpu
 export PRA_DIAG_OUTPUT="$runroot/$cond"
 bash scripts/local/inference/profile_beam_local.sh "$runroot/$cond.json" "$runroot/$cond" 0,1,2
 grep -qx 'launcher=0' "$runroot/$cond/status.txt"
 grep -qx 'tee=0' "$runroot/$cond/status.txt"
done
python scripts/local/study50/verify.py "$runroot"
