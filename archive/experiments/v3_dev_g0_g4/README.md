# V3 cross-model development runs

G0 = A0 zero shot, G1 = A2 BM25 4, G2 = D1 TA-BM25 4,
G3 = F1 BM25 32, G4 = F2 TA-BM25 32.
Use the existing Qwen3-8B A/D/F results for comparison. No old files needed here.
Original message content and example order are fixed. Native chat templates differ by model.
Date-aware templates get a fixed date for repeatability. Gemma 3 multimodal checkpoints use
AutoProcessor for text only. Use full local HF instruct checkpoints, CUDA BF16, one GPU
large enough for the model and context. No downloads, quantization, offload or truncation.
Only the pool is used to fit retrieval. No scoring, references or test data in this bundle.

From this extracted folder in the hokkien environment:

    python -B run_v3_g.py --dry-run

Run one model at a time. Edit folder names to match local checkpoints.
Smoke persists up to five rows. The full run validates and continues the same JSONL.
Use one writer per model. Do not rename or modify model directories during a run.

    for m in Qwen3-4B Qwen3-14B gemma-3-12b-it Llama-3.1-8B-Instruct Qwen2.5-7B-Instruct; do
      path="../models/$m"
      if [ ! -f "$path/config.json" ]; then echo "Missing $path"; continue; fi
      python -B run_v3_g.py --model "$path" --smoke && python -B run_v3_g.py --model "$path" || echo "Failed $m"
    done
    wc -l v3_dev_g0_g4_*.jsonl

Return one v3_dev_g0_g4_<model>.jsonl per model, 500 records each.
Check done_reason for length/empty outputs before interpreting scores.
