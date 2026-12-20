# S1-S4 | Qwen3-8B
In hokkien, extract at ~/projects/icl-HW3 and cd v3_queue.
bash run_queue.sh --dry-run
bash run_queue.sh
Run once. GPU 0 by default. One process loads the checkpoint once.
Optional --smoke runs the first four pending records. Same full command resumes complete lines.
The log is queue.log. Return queue_results.jsonl (1753 lines, 1741 generations).
S1 random 4, S2 random 32, S3 shuffled TA 4, S4 shuffled TA 32.
Retrieval seeds 13,21,42,87,123. Generation seed 42, greedy BF16 thinking off max 256.
Independent per-query Random uses seed:id. Shuffle permutes within exact source df bins per seed.
Offline merge: S1_42 from A1, S3_42 from E3_shuffle. For the 47 other exact
message matches, PRIOR in run_queue.py maps (arm,id) to (previous file suffix,arm).
Use all 100 IDs per condition. Score corpus per seed then summarize across seeds.
Only source-only dev and paired example pool are shipped.
