#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9<run_all.sh
flock -n 9 || { echo "Queue already running"; exit 1; }
export CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1
case "${1:-}" in
 --dry-run) exec python -B run_test.py --dry-run ;;
 --smoke|"") ;;
 *) echo "Use --dry-run, --smoke or no arguments"; exit 2 ;;
esac
models=(Qwen3-8B Qwen3-14B gemma-3-12b-it Llama-3.1-8B-Instruct Qwen3-4B Qwen2.5-7B-Instruct)
paths=()
for m in "${models[@]}"; do
    p="../models/$m"
    if [[ ! -f "$p/config.json" ]]; then p="../models/models/$m"; fi
    [[ -f "$p/config.json" ]] && compgen -G "$p/*.safetensors" >/dev/null || { echo "Missing checkpoint: $m"; exit 1; }
    paths+=("$p")
done
for p in "${paths[@]}"; do
    echo "Starting $p"
    python -u -B run_test.py --model "$p" "$@"
done
echo "Queue completed $*"
