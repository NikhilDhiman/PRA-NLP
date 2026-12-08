#!/usr/bin/env bash
set -euo pipefail
mode=${1:?integration or study}; root=${2:?fresh absolute directory}
[[ "$mode" == integration || "$mode" == study ]] && [[ "$root" = /* && ! -e "$root" ]] || exit 2
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd); cd "$repo/original_pra"
export PATH="$repo/.venv/bin:$PATH" PYTHONPATH="$repo/original_pra/src" PYTHONDONTWRITEBYTECODE=1
export PRA_ANSWER_POLICY=last_explicit PRA_TRACE_BEAM_CANDIDATES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cache=/data/nikhildhiman/PRA/outputs/local_setup/hf_cache/hub
export PRA_QUERY_MODEL_PATH="$cache/models--ncbi--MedCPT-Query-Encoder/snapshots/d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc" PRA_CROSS_MODEL_PATH="$cache/models--ncbi--MedCPT-Cross-Encoder/snapshots/71caf65d4927987813984f54c284405a13fcca49"
policy="$cache/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
python scripts/local/followup50/prepare.py "$mode" "$root"
python scripts/local/study50/preflight.py > "$root/provenance.json"
printf 'sample1=canonical E0 seed 123 (integration generates own sample1)\nsample2=124\nsample3=125\n' > "$root/seeds.txt"
git -C "$repo" diff --binary > "$root/tracked_changes.patch"
git -C "$repo" rev-parse HEAD > "$root/git_head.txt"
tar -czf "$root/code_snapshot.tar.gz" -C "$repo" original_pra/src/pra original_pra/scripts/local/study50 original_pra/scripts/local/followup50 original_pra/scripts/local/inference original_pra/tests
python -c 'import importlib.metadata as m; print("\n".join(sorted(str(x.metadata["Name"])+"=="+x.version for x in m.distributions())))' > "$root/packages.txt"
preflight() {
 nvidia-smi
 nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/ /,"",$1);gsub(/ /,"",$2);if($1==0||$1==1||$1==2){n++;if($2<28000)bad=1}}END{if(n!=3||bad)exit 1}'
 [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]] || { echo 'Active GPU compute process; stop to avoid disruption' >&2; return 1; }
 python - <<'PY'
import socket
with socket.socket() as s:s.bind(('127.0.0.1',8400))
PY
}
for cond in E1wide E2wide; do
 preflight
 export PRA_DIAG_OUTPUT="$root/$cond"
 bash scripts/local/inference/profile_beam_local.sh "$root/$cond.json" "$root/$cond" 0,1,2
 grep -qx 'launcher=0' "$root/$cond/status.txt";grep -qx 'tee=0' "$root/$cond/status.txt"
done
samples='2 3'; [[ "$mode" == integration ]] && samples='1 2 3'
for i in $samples; do
 preflight
 case "$i" in 1) seed=123;;2) seed=124;;3) seed=125;;esac
 dir="$root/E0sample$i"; mkdir "$dir"
 nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu --format=csv -l 1 > "$dir/gpu_samples.csv" 2> "$dir/gpu_sampler.log" & sampler=$!
 (while :;do date -u +%FT%TZ;ps -u "$(id -u)" -o rss= | awk '{s+=$1;if($1>m)m=$1}END{print s,m}';sleep 1;done) > "$dir/cpu_user_rss_samples.txt" & cpu=$!
 cleanup() { kill "$sampler" "$cpu" 2>/dev/null || true;wait "$sampler" "$cpu" 2>/dev/null || true; };trap cleanup EXIT
 start=$(date +%s);set +e
 CUDA_VISIBLE_DEVICES=0 python scripts/local/study50/policy_only.py --input "$root/input.jsonl" --output "$dir/results" --model "$policy" --seed "$seed" 2>&1 | tee "$dir/launcher.log"
 st=("${PIPESTATUS[@]}");set -e
 printf 'launcher=%s\ntee=%s\nelapsed_seconds=%s\n' "${st[0]}" "${st[1]}" "$(( $(date +%s) - start ))" > "$dir/status.txt"
 cleanup;trap - EXIT;[[ ${st[0]} == 0 && ${st[1]} == 0 ]] || exit 1
done
python scripts/local/followup50/vote.py "$root" "$mode"
python scripts/local/followup50/verify.py "$root" "$mode"
