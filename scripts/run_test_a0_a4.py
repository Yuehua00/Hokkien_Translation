"""Run the frozen A0–A4 comparison on the 100 source-only test inputs."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

from dictionary_lookup import DICTIONARY, load_dictionary, normalize
from dictionary_lookup_expanded import load_glosses
from run_dev_a1_a2_a4 import (
    BM25_B, BM25_K1, EN_TO_NAN_SYSTEM, PIVOT_SYSTEM, POOL, few_shot_prompt, selections,
)
from smoke_a0_a3 import (
    PLACE, QWEN_PATH, ROOT, SYSTEM, TITLE, append_row, by_id,
    exact_candidate_forms, prompts, protected_name_hits, read_jsonl, transformers_backend,
)


INPUTS = ROOT / "data/splits/test_inputs.jsonl"
OUTPUT = ROOT / "results/test_a0_a4_qwen3_8b.jsonl"
K = 4
SEED = 42
FINAL_KEYS = {("A0", "final_nan"), ("A1", "final_nan"), ("A2", "final_nan"),
              ("A3", "final_nan"), ("A4", "final_nan"), ("A4", "pivot_en")}


def dictionary_hits(rows):
    direct = load_dictionary(DICTIONARY)
    glosses = load_glosses()
    keys = sorted(direct.keys() | glosses.keys(), key=lambda key: (-len(key), key))
    matcher = re.compile("|".join(map(re.escape, keys)))
    result = {}
    for row in rows:
        hits = []
        source = row["source_zh"]
        for match in matcher.finditer(normalize(source)):
            key = match.group()
            forms = {item["target_nan"]: item["forms"] for item in direct.get(key, [])}
            senses = glosses.get(key, {})
            hits.append({
                "matched_zh": key,
                "start_normalized": match.start(),
                "end_normalized": match.end(),
                "candidates": [
                    {"target_nan": han, "direct_forms": forms.get(han, []),
                     "gloss_senses": senses.get(han, [])}
                    for han in sorted(forms.keys() | senses.keys())
                ],
            })
        result[str(row["id"])] = protected_name_hits(source, hits)
    return result


def run_stage(generate, output, completed, settings, row, arm, stage, system,
              prompt, examples=(), hits=(), pivot=None, blocked=False):
    key = (str(row["id"]), arm, stage)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    if key in completed:
        saved = completed[key]
        if saved["messages"] != messages:
            raise ValueError(f"Saved prompt differs for {key}")
        return saved

    response = {} if blocked else generate(messages)
    raw = response["message"]["content"] if not blocked else ""
    reason = response.get("done_reason")
    if blocked:
        status = "blocked_by_pivot"
    elif reason == "length":
        status = "truncated"
    elif not raw.strip():
        status = "empty"
    else:
        status = "ok"

    record = {
        "id": row["id"],
        "arm": arm,
        "stage": stage,
        "source_zh": row["source_zh"],
        "messages": messages,
        "status": status,
        "done_reason": reason,
        "translation_raw": raw,
        "translation_clean": raw.strip() if status == "ok" else "",
        "example_ids": [example["id"] for example, _ in examples],
        "retrieval_scores": [score for _, score in examples if score is not None],
        "dictionary_hits": list(hits),
        "candidate_form_matches": exact_candidate_forms(hits, raw) if status == "ok" else [],
        "pivot_en": pivot,
        "input_tokens": response.get("prompt_eval_count"),
        "output_tokens": response.get("eval_count"),
        "total_duration_ns": response.get("total_duration_ns", response.get("total_duration")),
        "settings": settings,
    }
    append_row(output, record)
    completed[key] = record
    print(f"{arm} {row['id']} {stage} {status}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=QWEN_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    inputs = by_id(read_jsonl(INPUTS))
    pool = sorted(by_id(read_jsonl(POOL)).values(), key=lambda row: row["id"])
    if len(inputs) != 100 or len(pool) != 1000:
        raise ValueError("Expected 100 test inputs and 1,000 Example Pool rows")
    if any(set(row) != {"id", "source_zh"} or not normalize(row["source_zh"]) for row in inputs.values()):
        raise ValueError("Expected nonempty source-only test inputs")
    rows = list(inputs.values())
    examples = selections(rows, pool, K, SEED)
    dictionary = dictionary_hits(rows)
    if args.dry_run:
        print("Verified 100 test inputs and 1,000 pool examples.")
        print("Expected 500 final records and 100 English pivot records.")
        return

    backend_settings, generate = transformers_backend(args)
    settings = {
        **backend_settings,
        "k": K,
        "random_seed": SEED,
        "bm25": {"unit": "source_char_bigram", "k1": BM25_K1, "b": BM25_B, "tie_break": "pool_id"},
        "a3_prompt": "contextual",
        "protected_name_patterns": [TITLE.pattern, PLACE.pattern],
        "selected_ids": list(inputs),
        "data_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (INPUTS, POOL, DICTIONARY)
        },
    }
    previous = read_jsonl(args.output) if args.output.exists() else []
    completed = {(str(row["id"]), row["arm"], row["stage"]): row for row in previous}
    if len(completed) != len(previous) or any(
        row["settings"] != settings or id not in inputs or (arm, stage) not in FINAL_KEYS
        for (id, arm, stage), row in completed.items()
    ):
        raise ValueError("Existing output has duplicate records or different settings")

    for row in rows:
        id = str(row["id"])
        source = row["source_zh"]
        hits = dictionary[id]
        direct_prompts = prompts(source, hits, "contextual")
        for arm in ("A0", "A1", "A2", "A3"):
            shots = examples[id].get(arm, ())
            prompt = few_shot_prompt(source, shots) if shots else direct_prompts[arm]
            run_stage(generate, args.output, completed, settings, row, arm, "final_nan", SYSTEM,
                      prompt, examples=shots, hits=hits if arm == "A3" else ())
        intermediate = run_stage(
            generate, args.output, completed, settings, row, "A4", "pivot_en",
            PIVOT_SYSTEM, f"華語原文：\n{source}",
        )
        english = intermediate["translation_clean"]
        run_stage(generate, args.output, completed, settings, row, "A4", "final_nan",
                  EN_TO_NAN_SYSTEM, f"英文原文：\n{english}", pivot=english,
                  blocked=intermediate["status"] != "ok")

    summary = Counter((row["arm"], row["stage"], row["status"]) for row in completed.values())
    for (arm, stage, status), count in sorted(summary.items()):
        print(f"{arm} {stage} {status}: {count}")


if __name__ == "__main__":
    main()
