Independent V2 Mandarin to Taiwanese. Unzip under ~/projects/icl-HW3.
Run from v3_test_t0_t7 in the hokkien environment with two free GPUs and flock.
bash run_all.sh --dry-run
bash run_all.sh --smoke  # first 7 rows per model, persisted
bash run_all.sh          # resumes validated complete rows, stops on error
Use the same checkpoint paths and environment on resume. One writer only.
Return six v3_test_t0_t7_*_dual.jsonl files, 2100 rows each.
T0 zero, T1-3 random/BM25/TA-BM25 k4, T4-6 same k32. Seed 42.
Original prompt, native chat, BF16 greedy, thinking off, 256 new tokens.
Pool-only fitting. No test references or scoring. T7 copies source_zh offline.
