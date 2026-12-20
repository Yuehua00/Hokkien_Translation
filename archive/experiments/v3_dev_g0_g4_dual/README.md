G0-G4 dual GPU runner
Extract alongside run_v3_g.py and the two original input JSONLs. This standalone variant uses the same prompts, retrieval, seed, greedy BF16 and max 256 new tokens. No test or references. One process per model, sequentially, no torchrun.
Use the original checkpoint path. Existing original JSONL prefixes are validated and copied with imported_single_gpu=true, retaining original settings. Do not run the original writer concurrently. Dual results are separate, include imported rows, and resume on rerun. Return only the dual files for these two models.
 
python -B run_v3_g_dual.py --dry-run
export CUDA_VISIBLE_DEVICES=0,1
for m in gemma-3-12b-it Qwen3-14B; do
  path="../models/$m"
  if [ ! -f "$path/config.json" ]; then path="../models/models/$m"; fi
  python -B run_v3_g_dual.py --model "$path" --smoke && python -B run_v3_g_dual.py --model "$path"
done
wc -l *_dual.jsonl

Accelerate balanced weights with a 19 GiB budget per GPU. This is not a cap on total runtime memory. CPU/disk placement rejected. Smoke targets first 5 records including imports.
