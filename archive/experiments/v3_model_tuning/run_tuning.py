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
DATA = Path(__file__).resolve().parents[3] / "data/reconstructed_v3"
SEED = 42


def build_indices(pool):
    documents, idf = build_bm25(pool)
    df = Counter()
    changed = Counter()
    for row, terms, _ in documents:
        df.update(terms.keys())
        changed.update(terms.keys() - bigrams(row["target_nan"]).keys())
    prob = {t: (changed[t] + 1) / (df[t] + 2) for t in df}
    return {
        "bm25": (documents, idf),
        "mix": (documents, {t: idf[t]*(0.5+0.5*prob[t]) for t in df}),
        "ta": (documents, {t: idf[t]*prob[t] for t in df}),
    }


ENHANCED = '你是一位專業的華語至臺灣台語翻譯者。\n\n目標語言為臺灣台語（Taiwanese Hokkien / Taiwanese Minnan）。\n\n翻譯要求：\n1. 使用自然、道地的臺灣台語漢字。\n2. 禁止使用粵語、廣東話的詞彙及語法。\n3. 將華語詞彙及語法轉換為符合臺灣台語習慣的表達。\n4. 保留原文的語意、專有名詞、數字及否定關係。\n5. 避免增加或省略原文資訊。\n6. 僅輸出翻譯結果。'
MODELS = ["Qwen3-14B", "gemma-3-12b-it", "Llama-3.1-8B-Instruct"]
ALPHA = {"bm25": 0, "mix": 0.5, "ta": 1}


def conditions():
    arms = {}
    for k in (32, 16, 64):
        for prompt in ("original", "enhanced"):
            for style in ("single", "multi"):
                for method in ALPHA:
                    if k != 32 and (prompt != "original" or style != "single" or method == "mix"):
                        continue
                    arms[f"{prompt}_{style}_{method}_{k}"] = (method, k, prompt, style)
    return arms


def make_jobs(rows, pool, arms):
    indices = build_indices(pool)
    jobs = []
    for row in rows:
        source = row["source_zh"]
        ranks = {name: retrieve(source,index,64) for name,index in indices.items()}
        for arm,(method,k,prompt,style) in arms.items():
            selected = ranks[method][:k]
            ids = [item["id"] for item,_ in selected]
            if len(set(ids)) != k:
                raise ValueError("Invalid retrieval count")
            messages = [dict(role="system",content=SYSTEM if prompt=="original" else ENHANCED)]
            if style == "single":
                messages.append(dict(role="user",content=few_shot_prompt(source,selected)))
            else:
                prefix = "\u83ef\u8a9e\u539f\u6587\uff1a\n"
                for item,_ in selected:
                    messages.append(dict(role="user",content=prefix+item["source_zh"]))
                    messages.append(dict(role="assistant",content=item["target_nan"]))
                messages.append(dict(role="user",content=prefix+source))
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
    if len(previous) > len(jobs):
        raise ValueError("Unexpected result count")
    for n, job in enumerate(jobs):
        method, k, prompt, style = arms[job["arm"]]
        config = dict(settings, k=k, prompt=prompt, style=style, alpha=ALPHA[method], retrieval=dict(method=method, k1=BM25_K1, b=BM25_B,
                      prior="Beta(1,1)", fit="pool_only"))
        if n < len(previous):
            old = previous[n]
            if old["settings"] != config or any(old[key] != value for key, value in job.items()):
                raise ValueError(f"Existing output differs at row {n+1}")
            if n == 0 or jobs[n-1]["id"] != job["id"]:
                cache.clear()
            cache[cache_key(job)] = old
            continue
        if args.smoke and n >= len(arms):
            break
        if n == 0 or jobs[n-1]["id"] != job["id"]:
            cache.clear()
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
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input hash mismatch: {name}")
    rows = read_jsonl(DATA/"development_inputs.jsonl")
    pool = sorted(read_jsonl(DATA/"example_pool.jsonl"), key=lambda r: r["id"])
    if len(by_id(rows)) != 100 or len(by_id(pool)) != 1000 or by_id(rows).keys() & by_id(pool).keys():
        raise ValueError("Invalid split")
    if any(set(row) != {"id","source_zh"} for row in rows):
        raise ValueError("Expected source-only input")
    arms = conditions()
    all_jobs = make_jobs(rows, pool, arms)
    if not args.model and not args.dry_run:
        parser.error("--model required")
    names = [args.model.name] if args.model else MODELS
    for name in names:
        if name not in MODELS:
            parser.error(f"Unknown model: {name}")
        pending = {a:v for a,v in arms.items() if a not in DONE[name]}
        jobs = [j for j in all_jobs if j["arm"] in pending
                and not (j["arm"] == "original_single_mix_32" and j["id"] in (26611,58249))]
        print(name, len(jobs), "new rows,", len({cache_key(j) for j in jobs}), "unique prompts")
        if not args.dry_run:
            import fcntl
            args.output = BASE / f"tuning_{name}.jsonl"
            with args.output.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run(args, jobs, pending)


DONE = {'Qwen3-14B': ['original_single_bm25_32', 'original_single_ta_32', 'original_single_bm25_16', 'original_single_ta_16', 'original_single_bm25_64', 'original_single_ta_64'], 'gemma-3-12b-it': ['original_single_bm25_32', 'original_single_ta_32'], 'Llama-3.1-8B-Instruct': ['original_single_bm25_32', 'original_single_ta_32']}


if __name__ == "__main__":
    main()
