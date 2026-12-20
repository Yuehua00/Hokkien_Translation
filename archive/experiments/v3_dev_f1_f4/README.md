# V3 F1-F4 | Original Prompt
F1 BM25 32, F2 TA-BM25 32, F3 BM25 64, F4 TA-BM25 64.
Same pool-only retrieval and greedy BF16 generation as E, seed 42, thinking disabled, max 256 new tokens. No prior result files needed.
Ties use ascending example ID. Zero-score padding occurs for 5 queries at 32 shots and 11 at 64 per method. 400 records, 398 unique prompts.
Use the same hokkien environment as E. From this directory run

    python -B run_v3_f.py --dry-run
    python -B run_v3_f.py --model ../models/Qwen3-8B --smoke
    python -B run_v3_f.py --model ../models/Qwen3-8B

Smoke writes the first four rows. Repeat the full command to resume a complete JSONL prefix. Run one writer at a time. Return v3_dev_f1_f4.jsonl for scoring. No reference answers, test set or weights included.
