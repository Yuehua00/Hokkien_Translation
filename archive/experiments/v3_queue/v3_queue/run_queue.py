import argparse

import hashlib

import json

from pathlib import Path


from time import perf_counter_ns

import unicodedata



SYSTEM = (
    "你是華語至臺灣台語的翻譯者。將給定的華語原文譯為以漢字為主的臺灣台語，"
    "保留專名、數字、否定和原意。只輸出譯文，不加說明。"
)

OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 256}

def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]

def by_id(rows):
    indexed = {str(row["id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate source, reference, or dictionary IDs")
    return indexed

def append_row(path, row):
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(row, ensure_ascii=False) + "\n")

def transformers_backend(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(args.model).resolve()
    if not path.is_dir():
        raise SystemExit(f"Local Transformers model directory not found: {path}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Transformers requires a CUDA GPU with BF16 support.")

    torch.manual_seed(SEED)
    model_files = {}
    for file in sorted(path.iterdir()):
        if file.is_file():
            stat = file.stat()
            model_files[file.name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    settings = {
        "backend": "transformers",
        "model": str(path),
        "model_files": model_files,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "options": {
            "dtype": "bfloat16",
            "enable_thinking": False,
            "do_sample": False,
            "max_new_tokens": OPTIONS["num_predict"],
        },
    }
    tokenizer = model = None

    def generate(messages):
        nonlocal tokenizer, model
        if model is None:
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, local_files_only=True,
            ).to("cuda").eval()

        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        input_tokens = inputs.input_ids.shape[-1]
        max_new_tokens = settings["options"]["max_new_tokens"]
        start = perf_counter_ns()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        tokens = output[0, input_tokens:].tolist()
        elapsed = perf_counter_ns() - start
        eos_ids = model.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        reached_limit = len(tokens) == max_new_tokens and tokens[-1] not in (eos_ids or [])
        return {
            "message": {"content": tokenizer.decode(tokens, skip_special_tokens=True)},
            "done_reason": "length" if reached_limit else "stop",
            "prompt_eval_count": input_tokens,
            "eval_count": len(tokens),
            "total_duration_ns": elapsed,
        }

    return settings, generate
from collections import Counter
import math
import random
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

hashes={'development_inputs.jsonl': '67bd52a04169d40a60bbe0599675d147b6ef937069829f85b33834880fcea346', 'example_pool.jsonl': 'd4fcb041fbe07648560880f0afda7dce2ace39537ee02628f7b0b38858950e38'}

BASE = Path(__file__).resolve().parent
SEED = 42


def build_indices(pool,seed):
    documents, idf = build_bm25(pool)
    df = Counter()
    changed = Counter()
    for row, terms, _ in documents:
        df.update(terms.keys())
        changed.update(terms.keys() - bigrams(row["target_nan"]).keys())
    prob = {t: (changed[t] + 1) / (df[t] + 2) for t in df}
    groups = {}
    for t in sorted(df):
        groups.setdefault(df[t], []).append(t)
    rng = random.Random(seed)
    shuffled = {}
    for count in sorted(groups):
        terms = groups[count]
        values = [prob[t] for t in terms]
        rng.shuffle(values)
        shuffled.update(zip(terms, values))

    return documents, {term: idf[term]*shuffled[term] for term in df}


def conditions(verify=False):
    arms = {}
    for group, method, k in (("S1","random",4), ("S2","random",32),
                             ("S3","shuffle",4), ("S4","shuffle",32)):
        for seed in (13,21,42,87,123):
            if verify or k != 4 or seed != 42:
                arms[f"{group}_{seed}"] = (method,k,seed)
    return arms


def make_jobs(rows,pool,arms):
    indices = {}
    jobs = []
    for arm,(method,k,seed) in arms.items():
        if method == "shuffle" and seed not in indices:
            indices[seed] = build_indices(pool,seed)
        for row in rows:
            if method == "random":
                rng = random.Random(f"{seed}:{row['id']}")
                selected = [(item,None) for item in rng.sample(pool,k)]
            else:
                selected = retrieve(row["source_zh"],indices[seed],k)
            ids = [item["id"] for item,_ in selected]
            if len(set(ids)) != k:
                raise ValueError("Invalid retrieval count")
            messages = [dict(role="system",content=SYSTEM),
                        dict(role="user",content=few_shot_prompt(row["source_zh"],selected))]
            jobs.append(dict(**row,arm=arm,stage="final_nan",messages=messages,
                             example_ids=ids,retrieval_scores=[score for _,score in selected]))
    return jobs


def cache_key(record):
    return (record["id"], record["source_zh"], json.dumps(record["messages"], sort_keys=True))


def run(args, jobs, arms):
    out = args.output
    settings, generate = transformers_backend(args)
    settings.update(seed=SEED, data_sha256=hashes, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cache = {}
    previous = read_jsonl(out) if out.exists() else []
    if previous:
        with out.open("rb") as source:
            source.seek(-1,2)
            if source.read(1) != b"\n":
                raise ValueError("Output missing final newline")
    if len(previous) > len(jobs):
        raise ValueError("Unexpected result count")
    for n, job in enumerate(jobs):
        method, k, seed = arms[job["arm"]]
        config = dict(settings, k=k, retrieval=dict(method=method, k1=BM25_K1, b=BM25_B,
                      prior="Beta(1,1)", fit="pool_only", seed=seed, shuffle="exact_df" if method=="shuffle" else None))
        if n < len(previous):
            old = previous[n]
            if old["settings"] != config or any(old[key] != value for key, value in job.items()):
                raise ValueError(f"Existing output differs at row {n+1}")
            cache[cache_key(job)] = old
            continue
        if args.smoke and n >= 4:
            break
        key = cache_key(job)
        if key in cache:
            prior = cache[key]
            result = {field: prior[field] for field in ("translation_raw", "translation_clean",
                      "done_reason", "input_tokens", "output_tokens")}
            result.update(reused_from=prior["arm"], total_duration_ns=None)
        else:
            response = generate(job["messages"])
            raw = response["message"]["content"]
            status = response["done_reason"] if raw.strip() else "empty"
            result = dict(translation_raw=raw, translation_clean=raw.strip() if status=="stop" else "",
                          done_reason=status, input_tokens=response["prompt_eval_count"],
                          output_tokens=response["eval_count"], total_duration_ns=response["total_duration_ns"],
                          reused_from=None)
        record = dict(job, settings=config, **result)
        append_row(out, record)
        cache.setdefault(key, record)
        print(n+1, job["arm"], job["id"], result["done_reason"], result["reused_from"] or "generated", flush=True)
    print("Records:", len(read_jsonl(out)))


PRIOR = {('S3_13', 53634): ('e1_e3', 'E1b'), ('S3_13', 62065): ('a0_a2', 'A2'), ('S3_13', 41187): ('e1_e3', 'E1a'), ('S3_13', 4699): ('e1_e3', 'E3_shuffle'), ('S3_13', 47611): ('e1_e3', 'E3_shuffle'), ('S3_13', 20854): ('e1_e3', 'E3_shuffle'), ('S3_13', 26341): ('e1_e3', 'E1c'), ('S3_13', 26611): ('a0_a2', 'A2'), ('S3_13', 38234): ('a0_a2', 'A2'), ('S3_13', 29466): ('d1_d3', 'D1'), ('S3_13', 31593): ('a0_a2', 'A2'), ('S3_13', 21832): ('a0_a2', 'A2'), ('S3_13', 56182): ('e1_e3', 'E3_shuffle'), ('S3_21', 4699): ('e1_e3', 'E3_shuffle'), ('S3_21', 36015): ('e1_e3', 'E3_frequency'), ('S3_21', 26611): ('a0_a2', 'A2'), ('S3_21', 31593): ('e1_e3', 'E1a'), ('S3_21', 58249): ('e1_e3', 'E1c'), ('S3_87', 62065): ('a0_a2', 'A2'), ('S3_87', 4699): ('e1_e3', 'E1a'), ('S3_87', 50602): ('e1_e3', 'E3_shuffle'), ('S3_87', 26611): ('a0_a2', 'A2'), ('S3_87', 57618): ('a0_a2', 'A2'), ('S3_87', 61548): ('e1_e3', 'E1b'), ('S3_123', 49284): ('a0_a2', 'A2'), ('S3_123', 4699): ('e1_e3', 'E3_shuffle'), ('S3_123', 35658): ('a0_a2', 'A2'), ('S3_123', 45769): ('e1_e3', 'E3_shuffle'), ('S3_123', 38303): ('d1_d3', 'D3'), ('S3_123', 26341): ('e1_e3', 'E1c'), ('S3_123', 26611): ('a0_a2', 'A2'), ('S3_123', 38234): ('e1_e3', 'E1b'), ('S3_123', 34299): ('e1_e3', 'E3_shuffle'), ('S3_123', 31593): ('a0_a2', 'A2'), ('S3_123', 58249): ('a0_a2', 'A2'), ('S4_13', 20854): ('f1_f4', 'F2'), ('S4_13', 26341): ('f1_f4', 'F2'), ('S4_13', 26611): ('f1_f4', 'F1'), ('S4_21', 26611): ('f1_f4', 'F1'), ('S4_21', 58249): ('f1_f4', 'F2'), ('S4_42', 20854): ('f1_f4', 'F2'), ('S4_42', 26341): ('f1_f4', 'F2'), ('S4_42', 26611): ('f1_f4', 'F1'), ('S4_42', 58249): ('f1_f4', 'F1'), ('S4_87', 26611): ('f1_f4', 'F1'), ('S4_123', 26611): ('f1_f4', 'F1'), ('S4_123', 58249): ('f1_f4', 'F1')}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="../models/Qwen3-8B")
    parser.add_argument("--output", type=Path, default=BASE/"queue_results.jsonl")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name, expected in hashes.items():
        if hashlib.sha256((BASE/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input hash mismatch: {name}")
    rows = read_jsonl(BASE/"development_inputs.jsonl")
    pool = sorted(read_jsonl(BASE/"example_pool.jsonl"), key=lambda r: r["id"])
    if len(by_id(rows)) != 100 or len(by_id(pool)) != 1000 or by_id(rows).keys() & by_id(pool).keys():
        raise ValueError("Invalid split")
    if any(set(row) != {"id","source_zh"} for row in rows):
        raise ValueError("Expected source-only input")
    arms = conditions()
    jobs = make_jobs(rows, pool, arms)
    jobs = [job for job in jobs if (job["arm"],job["id"]) not in PRIOR]
    print(f"Verified {len(rows)} inputs, {len(pool)} examples, {len(jobs)} prompts")
    if not args.dry_run:
        if Path(args.model).resolve().name != "Qwen3-8B":
            parser.error("Use the same Qwen3-8B directory as A and E")
        run(args, jobs, arms)


if __name__ == "__main__":
    main()
