# Mandarin to Taiwanese Hokkien | V3 development tuning
Extract in ~/projects/icl-HW3. In hokkien, cd v3_model_tuning and run
    bash run_all.sh --dry-run
    bash run_all.sh --smoke
    bash run_all.sh
Repeat full command to resume complete JSONL rows. Only one batch at once.
Smoke targets first input per model. Models run sequentially across CUDA 0 and 1.
For one model use CUDA_VISIBLE_DEVICES=0,1 python -B run_tuning.py --model ../models/Qwen3-14B
Use original checkpoints and environment. BF16 greedy, 256 tokens, no thinking, seed 42.
At k=32: Original or B Enhanced system x single or alternating example turns x
BM25 (alpha 0), mix (0.5), TA (1). At 16 and 64: Original single, BM25 or TA.
Pool-only fit. Development inputs contain IDs and Mandarin only.
Prior outputs stay on scoring machine. Merge by model and ID:
original_single_bm25_32 and original_single_ta_32 use G3 and G4.
Qwen3-14B original single 16 and 64 BM25/TA use H1,H2,H3,H4 respectively.
For original_single_mix_32 IDs 26611 and 58249 use that model's G3 identical messages.
Return tuning_Qwen3-14B.jsonl (998), tuning_gemma-3-12b-it.jsonl (1398),
tuning_Llama-3.1-8B-Instruct.jsonl (1398). Preserve failures for scoring.
Use development only for selection. Select by corpus chrF, then lower failure rate,
then fewer input tokens. Freeze before independent evaluation.
