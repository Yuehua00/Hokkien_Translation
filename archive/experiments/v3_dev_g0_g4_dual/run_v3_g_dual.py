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

    import accelerate
    if torch.cuda.device_count() != 2:
        raise SystemExit("Expose exactly two GPUs via CUDA_VISIBLE_DEVICES=0,1")
    torch.manual_seed(SEED)
    cfg = json.loads((path/"config.json").read_text(encoding="utf8"))
    family = cfg["model_type"]
    model_files = {}
    for file in sorted(path.iterdir()):
        if file.is_file():
            stat = file.stat()
            model_files[file.name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    settings = {
        "placement": {"device_map":"balanced","cap_gib":19,"accelerate":accelerate.__version__},
        "backend": "transformers",
        "family": family, "template": "native", "date_string": "26 Jul 2024",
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
    tokenizer = model = template = None

    def generate(messages):
        nonlocal tokenizer, model, template
        if model is None:
            loader = AutoModelForCausalLM
            if family == "gemma3":
                from transformers import AutoProcessor, AutoModelForImageTextToText
                template = AutoProcessor.from_pretrained(path, local_files_only=True)
                tokenizer = template.tokenizer
                loader = AutoModelForImageTextToText
            else:
                template = tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = loader.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True,
                device_map="balanced", max_memory={0:"19GiB",1:"19GiB"}).eval()
            devices = {str(v).replace("cuda:", "") for v in model.hf_device_map.values()}
            print("Model devices:", sorted(devices), flush=True)
            if devices != {"0","1"}:
                raise RuntimeError("Expected both GPUs and no CPU/disk offload")

        chat = messages
        if family == "gemma3":
            chat = [dict(role=m["role"], content=[dict(type="text", text=m["content"])]) for m in messages]
        prompt = template.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            date_string="26 Jul 2024",
        )
        if any(m["content"] not in prompt for m in messages):
            raise ValueError("Template changed or dropped original prompt content")
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.get_input_embeddings().weight.device)
        input_tokens = inputs.input_ids.shape[-1]
        max_new_tokens = settings["options"]["max_new_tokens"]
        limit = getattr(getattr(model.config, "text_config", model.config), "max_position_embeddings", None)
        if limit and input_tokens + max_new_tokens > limit:
            raise ValueError(f"Context overflow: {input_tokens}+{max_new_tokens}>{limit}")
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


def build_indices(pool):
    documents, idf = build_bm25(pool)
    df = Counter()
    changed = Counter()
    for row, terms, _ in documents:
        df.update(terms.keys())
        changed.update(terms.keys() - bigrams(row["target_nan"]).keys())
    prob = {t: (changed[t] + 1) / (df[t] + 2) for t in df}
    return {"bm25": (documents,idf), "ta": (documents,{t:idf[t]*prob[t] for t in df})}


def conditions():
    return {"G0": ("none",0), "G1": ("bm25",4), "G2": ("ta",4),
            "G3": ("bm25",32), "G4": ("ta",32)}


def make_jobs(rows, pool, arms):
    indices = build_indices(pool)
    jobs = []
    for row in rows:
        ranks = {name: retrieve(row["source_zh"], index, 32) for name, index in indices.items()}
        for arm, (method, k) in arms.items():
            selected = ranks[method][:k] if k else []
            ids = [item["id"] for item, _ in selected]
            if len(set(ids)) != k:
                raise ValueError("Invalid retrieval count")
            messages = [dict(role="system", content=SYSTEM),
                        dict(role="user", content=few_shot_prompt(row["source_zh"], selected) if k else "\u83ef\u8a9e\u539f\u6587\uff1a\n"+row["source_zh"])]
            jobs.append(dict(**row, arm=arm, stage="final_nan", messages=messages,
                             example_ids=ids, retrieval_scores=[score for _, score in selected]))
    return jobs


def cache_key(record):
    return (record["id"], record["source_zh"], json.dumps(record["messages"], sort_keys=True))


def run(args, jobs, arms):
    out = args.output
    settings, generate = transformers_backend(args)
    settings.update(seed=SEED, data_sha256=hashes, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cache = {}
    previous = read_jsonl(out) if out.exists() else []
    original = out.with_name(out.name.removesuffix("_dual.jsonl") + ".jsonl")
    prior_rows = read_jsonl(original) if original.is_file() else []
    if len(previous) > len(jobs) or len(prior_rows) > len(jobs):
        raise ValueError("Unexpected result count")
    for n, job in enumerate(jobs):
        method, k = arms[job["arm"]]
        config = dict(settings, k=k, retrieval=dict(method=method, k1=BM25_K1, b=BM25_B,
                      prior="Beta(1,1)", fit="pool_only"))
        if (n >= len(previous) and n < len(prior_rows)) or (n < len(previous) and previous[n].get("imported_single_gpu")):
            old = previous[n] if n < len(previous) else prior_rows[n]
            expected = dict(config, script_sha256="9368b2919a553bd3f0dad4351e3d71edfc8069cab6d872eae8ceafe43131141f")
            expected.pop("placement")
            if old["settings"] != expected or any(old[k] != v for k,v in job.items()):
                raise ValueError(f"Single-GPU result mismatch at row {n+1}")
            if n >= len(previous):
                if args.smoke and n >= len(arms):
                    break
                append_row(out,dict(old, imported_single_gpu=True))
            cache[cache_key(job)] = old
            continue
        if n < len(previous):
            old = previous[n]
            if old["settings"] != config or any(old[key] != value for key, value in job.items()):
                raise ValueError(f"Existing output differs at row {n+1}")
            cache[cache_key(job)] = old
            continue
        if args.smoke and n >= len(arms):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)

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
    print(f"Verified {len(rows)} inputs, {len(pool)} examples, {len(jobs)} prompts")
    if not args.dry_run:
        if not args.model:
            parser.error("--model is required for inference")
        args.model = args.model.resolve()
        if args.model.name.lower() not in {"gemma-3-12b-it","qwen3-14b"}:
            print("Only gemma-3-12b-it and Qwen3-14B supported.")
            return
        args.output = BASE / f"v3_dev_g0_g4_{args.model.name}_dual.jsonl"
        run(args, jobs, arms)


if __name__ == "__main__":
    main()
