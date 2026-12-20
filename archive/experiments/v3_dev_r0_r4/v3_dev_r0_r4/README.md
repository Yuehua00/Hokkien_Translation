# V3 Taiwanese Hokkien to Taiwan Mandarin
R0 zero, R1 BM25 4, R2 TA-BM25 4, R3 BM25 32, R4 TA-BM25 32.
Native Taiwanese source from the V3 pairs. Fit IDF and TA probabilities on the reverse pool only.
Qwen3-14B BF16 greedy, seed 42, thinking off, 256 new tokens, balanced GPU weights 19 GiB per GPU.
Use the hokkien environment. Extract once in ~/projects/icl-HW3 and enter v3_dev_r0_r4.

    export CUDA_VISIBLE_DEVICES=0,1
    model=../models/Qwen3-14B
    if [ ! -f "$model/config.json" ]; then model=../models/models/Qwen3-14B; fi
    python -B run_v3_r.py --dry-run
    python -B run_v3_r.py --model "$model" --smoke
    python -B run_v3_r.py --model "$model"

One process uses both GPUs. Smoke writes 5 rows. Resume with the full command after complete JSONL lines.
Return v3_dev_r0_r4_Qwen3-14B_dual.jsonl (500 rows). Score externally against V3 development source_zh by ID.
