#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == --dry-run ]]; then
    exec python -B run_queue.py --dry-run
fi
exec 9<run_queue.sh
flock -n 9 || { echo "Queue already running"; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
model=../models/Qwen3-8B
if [[ ! -f "$model/config.json" ]]; then
    model=../models/models/Qwen3-8B
fi
[[ -f "$model/config.json" ]] || { echo "Missing Qwen3-8B"; exit 1; }
python -u -B run_queue.py --model "$model" "$@" 2>&1 | tee -a queue.log
