# V3 Qwen3-14B dual GPU
H1 BM25 16, H2 TA-BM25 16, H3 BM25 64, H4 TA-BM25 64.
Reuse G3/G4 externally for 32. No G files required. Same Original Prompt, pool-only ranking,
seed 42, BF16 greedy, thinking off, max 256 new tokens, balanced 19 GiB weight budget per GPU.
Extract from ~/projects/icl-HW3. In the extracted directory, using the same hokkien environment:

    export CUDA_VISIBLE_DEVICES=0,1
    model=../models/Qwen3-14B
    if [ ! -f "$model/config.json" ]; then model=../models/models/Qwen3-14B; fi
    python -B run_v3_h.py --dry-run
    python -B run_v3_h.py --model "$model" --smoke
    python -B run_v3_h.py --model "$model"

One writer only. Smoke writes the first four rows. Repeat full command to resume after a complete JSONL row.
Return v3_dev_h1_h4_Qwen3-14B_dual.jsonl (400 rows, 398 distinct prompts).
