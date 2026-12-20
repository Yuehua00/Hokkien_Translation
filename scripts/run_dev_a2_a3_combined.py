"""Run A2 with the finalized A3 dictionary hints on 100 development inputs."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

from run_dev_a1_a2_a4 import BM25_B, BM25_K1, POOL, build_bm25, few_shot_prompt, retrieve
from run_test_a0_a4 import K, SEED, run_stage
from smoke_a0_a3 import (
    HITS, INPUTS, PLACE, QWEN_PATH, ROOT, SYSTEM, TITLE, by_id, prompts,
    protected_name_hits, read_jsonl, transformers_backend,
)


ARM = "A2+A3"
STAGE = "final_nan"
OUTPUT = ROOT / "results/development_a2_a3_combined_qwen3_8b.jsonl"


def prepare():
    inputs = by_id(read_jsonl(INPUTS))
    lexicon = by_id(read_jsonl(HITS))
    pool = sorted(by_id(read_jsonl(POOL)).values(), key=lambda row: row["id"])
    if len(inputs) != 100 or inputs.keys() != lexicon.keys() or len(pool) != 1000:
        raise ValueError("Expected 100 aligned development rows and 1,000 pool examples")
    if inputs.keys() & {str(row["id"]) for row in pool}:
        raise ValueError("Example Pool and development IDs overlap")

    index = build_bm25(pool)
    plan = []
    for key, row in inputs.items():
        source = row["source_zh"]
        if set(row) != {"id", "source_zh"} or source != lexicon[key]["source_zh"]:
            raise ValueError(f"Unexpected input or dictionary schema for {key}")
        hits = protected_name_hits(source, lexicon[key]["hits"])
        shots = retrieve(source, index, K)
        dictionary_prompts = prompts(source, hits, "contextual")
        dictionary_suffix = dictionary_prompts["A3"].removeprefix(dictionary_prompts["A0"])
        plan.append((row, shots, hits, few_shot_prompt(source, shots) + dictionary_suffix))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=QWEN_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = prepare()
    if args.dry_run:
        covered = sum(bool(hits) for _, _, hits, _ in plan)
        print(f"Validated {len(plan)} inputs; {covered} with dictionary hints; {len(plan) - covered} A2-only prompts.")
        return

    backend_settings, generate = transformers_backend(args)
    settings = {
        **backend_settings,
        "k": K,
        "random_seed": SEED,
        "bm25": {"unit": "source_char_bigram", "k1": BM25_K1, "b": BM25_B, "tie_break": "pool_id"},
        "a3_prompt": "contextual",
        "protected_name_patterns": [TITLE.pattern, PLACE.pattern],
        "selected_ids": [str(row["id"]) for row, _, _, _ in plan],
        "data_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (INPUTS, POOL, HITS)
        },
    }
    previous = read_jsonl(args.output) if args.output.exists() else []
    completed = {(str(row["id"]), row["arm"], row["stage"]): row for row in previous}
    valid = {(id, ARM, STAGE) for id in settings["selected_ids"]}
    if len(completed) != len(previous) or not completed.keys() <= valid or any(
        row["settings"] != settings for row in previous
    ):
        raise ValueError("Existing output has duplicate records or different settings")

    for row, shots, hits, prompt in plan:
        run_stage(generate, args.output, completed, settings, row, ARM, STAGE, SYSTEM,
                  prompt, examples=shots, hits=hits)
    print(f"{ARM} results: {dict(Counter(row['status'] for row in completed.values()))}")


if __name__ == "__main__":
    main()
