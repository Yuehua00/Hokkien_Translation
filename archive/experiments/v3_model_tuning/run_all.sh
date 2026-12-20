#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0,1
if [[ "${1:-}" == --dry-run ]]; then
    exec python -B run_tuning.py --dry-run
fi
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --smoke ) ]]; then
    echo "Usage: bash run_all.sh [--dry-run|--smoke]" >&2
    exit 2
fi
status=0
for name in Qwen3-14B gemma-3-12b-it Llama-3.1-8B-Instruct; do
    path="../models/$name"
    if [[ ! -f "$path/config.json" ]]; then
        path="../models/models/$name"
    fi
    if [[ ! -f "$path/config.json" ]]; then
        echo "Missing $name" >&2
        status=1
        continue
    fi
    echo "Running $path"
    if ! python -B run_tuning.py --model "$path" "$@"; then
        echo "Failed $name" >&2
        status=1
    fi
done
exit "$status"
