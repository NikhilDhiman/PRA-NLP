#!/usr/bin/env bash
# A new output directory is required; never reuse a prior run.
set -euo pipefail
config=${1:?config YAML required}
output=${2:?new output directory required}
gpus=${3:-0,1,2}
mkdir "$output"
export PRA_OUTPUT_ROOT="$output" PRA_PROFILE_JSONL="$output/profile.jsonl"
nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu --format=csv -l 1 > "$output/gpu_samples.csv" 2> "$output/gpu_sampler.log" &
sampler=$!
( while :; do date -u +%FT%TZ; ps -u "$(id -u)" -o rss= | awk '{sum+=$1; if ($1>max) max=$1} END {print sum, max}'; sleep 1; done ) > "$output/cpu_user_rss_samples.txt" &
cpu_sampler=$!
cleanup() { kill "$sampler" "$cpu_sampler" 2>/dev/null || true; wait "$sampler" "$cpu_sampler" 2>/dev/null || true; }
trap cleanup EXIT
start=$(date +%s)
set +e
bash scripts/local/inference/pra_beam_local.sh "$config" "$gpus" 2>&1 | tee "$output/launcher.log"
statuses=("${PIPESTATUS[@]}")
set -e
printf 'launcher=%s\ntee=%s\nelapsed_seconds=%s\n' "${statuses[0]}" "${statuses[1]}" "$(( $(date +%s) - start ))" > "$output/status.txt"
exit "${statuses[0]}"
