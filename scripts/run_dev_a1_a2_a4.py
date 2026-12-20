"""Run A1, A2 and A4 on the development split using local Transformers."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import random
import unicodedata

from smoke_a0_a3 import (
    INPUTS, REFERENCES, ROOT, SYSTEM, append_row, by_id, read_jsonl,
    transformers_backend,
)


POOL = ROOT / "data/splits/example_pool.jsonl"
OUTPUT = ROOT / "results/development_a1_a2_a4_qwen3_8b.jsonl"
ARMS = ("A1", "A2", "A4")
PIVOT_SYSTEM = "將給定的華語原文翻譯成英文。保留專名、數字、否定與原意。只輸出英文譯文。"
EN_TO_NAN_SYSTEM = SYSTEM.replace("華語", "英文")
BM25_K1 = 1.5
BM25_B = 0.75


def bigrams(text):
    chars = "".join(
        char for char in unicodedata.normalize("NFC", text)
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )
    return Counter(chars[i:i + 2] for i in range(len(chars) - 1))


def build_bm25(pool):
    documents = [(row, bigrams(row["source_zh"])) for row in pool]
    frequencies = Counter(term for _, terms in documents for term in terms)
    count = len(documents)
    average_length = sum(sum(terms.values()) for _, terms in documents) / count
    weights = {
        term: math.log1p((count - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in frequencies.items()
    }
    return [
        (
            row,
            terms,
            BM25_K1 * (1 - BM25_B + BM25_B * sum(terms.values()) / average_length),
        )
        for row, terms in documents
    ], weights


def retrieve(source, index, k):
    documents, weights = index
    query = sorted(bigrams(source).keys() & weights.keys())
    scored = []
    for row, terms, length_factor in documents:
        score = sum(
            weights[term] * terms[term] * (BM25_K1 + 1) / (terms[term] + length_factor)
            for term in query if term in terms
        )
        scored.append((row, score))
    return sorted(scored, key=lambda item: (-item[1], item[0]["id"]))[:k]


def few_shot_prompt(source, examples):
    blocks = [
        f"華語原文：\n{row['source_zh']}\n臺灣台語譯文：\n{row['target_nan']}"
        for row, _ in examples
    ]
    return "\n\n".join(["以下是華語至臺灣台語的翻譯範例。", *blocks, f"華語原文：\n{source}"])


def selections(rows, pool, k, seed):
    index = build_bm25(pool)
    return {
        str(row["id"]): {
            "A1": [(example, None) for example in random.Random(f"{seed}:{row['id']}").sample(pool, k)],
            "A2": retrieve(row["source_zh"], index, k),
        }
        for row in rows
    }


def run_stage(generate, output, completed, settings, row, arm, stage, system,
              prompt, examples=(), reference=None, pivot=None):
    key = (str(row["id"]), arm, stage)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    if key in completed:
        previous = completed[key]
        if previous["messages"] != messages:
            raise ValueError(f"Saved prompt differs for {key}")
        return previous["translation_clean"]

    response = generate(messages)
    raw = response["message"]["content"]
    if not raw.strip() or response.get("done_reason") == "length":
        raise RuntimeError(f"Empty or truncated output for {key}; rerun to resume")
    record = {
        "id": row["id"],
        "arm": arm,
        "stage": stage,
        "source_zh": row["source_zh"],
        "messages": messages,
        "example_ids": [example["id"] for example, _ in examples],
        "retrieval_scores": [score for _, score in examples if score is not None],
        "translation_raw": raw,
        "translation_clean": raw.strip(),
        "input_tokens": response.get("prompt_eval_count"),
        "output_tokens": response.get("eval_count"),
        "total_duration_ns": response.get("total_duration"),
        "settings": settings,
    }
    if reference is not None:
        record["reference_nan"] = reference
    if pivot is not None:
        record["pivot_en"] = pivot
    append_row(output, record)
    print(f"{arm} {row['id']} {stage} complete", flush=True)
    return record["translation_clean"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Local Transformers model directory")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ids", nargs="+", help="Select development IDs for a smaller run")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    inputs = by_id(read_jsonl(INPUTS))
    refs = by_id(read_jsonl(REFERENCES))
    pool = sorted(by_id(read_jsonl(POOL)).values(), key=lambda row: row["id"])
    if len(inputs) != 100 or inputs.keys() != refs.keys() or len(pool) != 1000:
        raise ValueError("Expected 100 paired development IDs and 1,000 pool examples")
    if any(set(row) != {"id", "source_zh"} for row in inputs.values()):
        raise ValueError("Use the source-only development input")
    if inputs.keys() & {str(row["id"]) for row in pool}:
        raise ValueError("Example Pool and development IDs overlap")
    if not 1 <= args.k <= len(pool):
        parser.error("--k must be between 1 and the Example Pool size")
    ids = args.ids or list(inputs)
    if len(set(ids)) != len(ids) or not set(ids) <= inputs.keys():
        parser.error("--ids must contain distinct development IDs")
    rows = [inputs[id] for id in ids]
    examples = selections(rows, pool, args.k, args.seed)
    zero_score_rows = sum(any(score == 0 for _, score in pair["A2"]) for pair in examples.values())
    print(f"Development rows: {len(rows)}; pool: {len(pool)}; k={args.k}; seed={args.seed}")
    print(f"Final translations: {len(rows) * len(ARMS)}; English pivots: {len(rows)}")
    print(f"A2 rows with at least one zero-score example: {zero_score_rows}")
    if args.dry_run:
        return

    backend_settings, generate = transformers_backend(args)
    settings = {
        **backend_settings,
        "k": args.k,
        "random_seed": args.seed,
        "bm25": {"unit": "source_char_bigram", "k1": BM25_K1, "b": BM25_B, "tie_break": "pool_id"},
        "selected_ids": ids,
        "data_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (INPUTS, REFERENCES, POOL)
        },
    }
    previous = read_jsonl(args.output) if args.output.exists() else []
    completed = {(str(row["id"]), row["arm"], row["stage"]): row for row in previous}
    if len(completed) != len(previous) or any(row["settings"] != settings for row in previous):
        raise ValueError("Existing output has duplicate records or different settings")

    for row in rows:
        id = str(row["id"])
        reference = refs[id]["target_nan"]
        for arm in ("A1", "A2"):
            shots = examples[id][arm]
            run_stage(generate, args.output, completed, settings, row, arm, "final_nan", SYSTEM,
                      few_shot_prompt(row["source_zh"], shots), shots, reference=reference)
        pivot = run_stage(generate, args.output, completed, settings, row, "A4", "pivot_en",
                          PIVOT_SYSTEM, f"華語原文：\n{row['source_zh']}")
        run_stage(generate, args.output, completed, settings, row, "A4", "final_nan",
                  EN_TO_NAN_SYSTEM, f"英文原文：\n{pivot}", reference=reference, pivot=pivot)


if __name__ == "__main__":
    main()
