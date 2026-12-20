import argparse

import hashlib

import json

from pathlib import Path

import re

from time import perf_counter_ns

import unicodedata

from urllib.request import Request, urlopen

SYSTEM = """你是一位專業的華語至臺灣台語翻譯者。

目標語言為臺灣台語（Taiwanese Hokkien / Taiwanese Minnan）。

翻譯要求：
1. 使用自然、道地的臺灣台語漢字。
2. 禁止使用粵語、廣東話的詞彙及語法。
3. 將華語詞彙及語法轉換為符合臺灣台語習慣的表達。
4. 保留原文的語意、專有名詞、數字及否定關係。
5. 避免增加或省略原文資訊。
6. 僅輸出翻譯結果。"""
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 256}

def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]

def by_id(rows):
    indexed = {str(row["id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate source, reference, or dictionary IDs")
    return indexed

def prompts(source, hits, a3_prompt="original"):
    plain = f"華語原文：\n{source}"
    if not hits:
        return {"B0": plain, "A3": plain}
    hints = [
        hit["matched_zh"] + " → " + "、".join(candidate["target_nan"] for candidate in hit["candidates"])
        for hit in hits
    ]
    context = "以下字典詞彙僅供參考。依原文語境選用，遇到不合句意的候選可略過。"
    if a3_prompt == "contextual":
        context = (
            "以下字典候選僅供參考。只有候選能保留原句詞義及語法功能時才採用，"
            "不合句意或無法確定時就略過，照原句翻譯。完整保留人名、地名與機關名稱，"
            "勿用候選替換名稱中的一部分。保留原句的數量，勿添加原文未提供的數字或量詞。"
        )
    return {"B0": plain, "A3": "\n".join([plain, "", context, *hints])}

def append_row(path, row):
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(row, ensure_ascii=False) + "\n")

def transformers_backend(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = (Path(args.model) if args.model else Path("../models/Qwen3-8B")).resolve()
    if not path.is_dir():
        raise SystemExit(f"Local Transformers model directory not found: {path}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Transformers requires a CUDA GPU with BF16 support.")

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
import argparse

from collections import Counter

import hashlib

import math

from pathlib import Path

import random

import unicodedata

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
            "B1": [(example, None) for example in random.Random(f"{seed}:{row['id']}").sample(pool, k)],
            "B2": retrieve(row["source_zh"], index, k),
        }
        for row in rows
    }
hashes={'development_inputs.jsonl': '67bd52a04169d40a60bbe0599675d147b6ef937069829f85b33834880fcea346', 'example_pool.jsonl': 'd4fcb041fbe07648560880f0afda7dce2ace39537ee02628f7b0b38858950e38'}

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--model',default='../models/Qwen3-8B')
parser.add_argument('--dry-run',action='store_true')
parser.add_argument('--smoke',action='store_true')
args = parser.parse_args()
inputs,examples = [base/name for name in hashes]
assert all(hashlib.sha256((base/name).read_bytes()).hexdigest()==h for name,h in hashes.items())
rows = read_jsonl(inputs)
pool = sorted(read_jsonl(examples),key=lambda r:r['id'])
assert len(by_id(rows))==100 and len(by_id(pool))==1000
assert not by_id(rows).keys() & by_id(pool).keys()
assert all(set(r)=={'id','source_zh'} for r in rows)
shots = selections(rows,pool,4,42)
jobs = []
for row in rows:
    for arm in ('B0','B1','B2'):
        ex=shots[str(row['id'])].get(arm,[])
        assert len(ex)==(0 if arm=='B0' else 4)
        prompt=few_shot_prompt(row['source_zh'],ex) if ex else prompts(row['source_zh'],[])['B0']
        messages=[dict(role='system',content=SYSTEM),dict(role='user',content=prompt)]
        jobs.append((row,arm,ex,messages))
print('Verified 100 inputs, 1000 examples, 300 prompts')
if args.dry_run:
    raise SystemExit(0)
settings,generate=transformers_backend(args)
settings.update(k=4,seed=42,data_sha256=hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
out=base/'v3_dev_b0_b2.jsonl'
previous=read_jsonl(out) if out.exists() else []
if len(previous)>300:raise ValueError('Unexpected output length')
for n,(row,arm,ex,messages) in enumerate(jobs[:3] if args.smoke else jobs):
    if n<len(previous):
        old=previous[n]
        if (old['settings'],old['id'],old['arm'],old['messages'])!=(settings,row['id'],arm,messages):
            raise ValueError('Existing result does not match this run')
        continue
    result=generate(messages)
    raw=result['message']['content']
    status=result['done_reason'] if raw.strip() else 'empty'
    append_row(out,dict(**row,arm=arm,stage='final_nan',messages=messages,settings=settings,
        example_ids=[e['id'] for e,_ in ex],retrieval_scores=[s for _,s in ex if s is not None],
        translation_raw=raw,translation_clean=raw.strip() if status=='stop' else '',
        done_reason=status,input_tokens=result['prompt_eval_count'],output_tokens=result['eval_count'],
        total_duration_ns=result['total_duration_ns']))
    print(n+1,arm,row['id'],status,flush=True)
print('Records:',len(read_jsonl(out)))
