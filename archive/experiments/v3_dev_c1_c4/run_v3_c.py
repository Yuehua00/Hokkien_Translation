import argparse

import hashlib

import json

from pathlib import Path

import re

from time import perf_counter_ns

import unicodedata

from urllib.request import Request, urlopen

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

import numpy as np

CONFIG = dict(encoder="BAAI/bge-small-zh-v1.5", pooling="CLS", prefix="", rrf=60,
              mmr=0.7, k1=BM25_K1, b=BM25_B, coverage="unique bigram IDF gain")


def encode(rows, encoder):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(encoder)
    model = AutoModel.from_pretrained(encoder).cpu().eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            texts = [r["source_zh"] for r in rows[start:start + 32]]
            tokens = tokenizer(texts, padding=True, return_tensors="pt")
            cls = model(**tokens).last_hidden_state[:, 0]
            batches.append(torch.nn.functional.normalize(cls.float(), dim=1).numpy())
    return np.concatenate(batches), getattr(model.config, "_commit_hash", None)


def select(row, pool, index, cosine, similarity):
    # Pool is sorted by ID, so stable ties use smaller IDs.
    dense = np.argsort(-cosine, kind="stable")
    sparse = {item["id"]: score for item, score in retrieve(row["source_zh"], index, len(pool))}
    bm = np.array([sparse[item["id"]] for item in pool])
    hybrid = 1 / (CONFIG["rrf"] + 1 + np.argsort(dense))
    positive = np.flatnonzero(bm > 0)
    order = positive[np.argsort(-bm[positive], kind="stable")]
    hybrid[order] += 1 / (CONFIG["rrf"] + 1 + np.arange(len(order)))
    fused = np.argsort(-hybrid, kind="stable")
    documents, weights = index
    remaining = set(bigrams(row["source_zh"]))
    coverage = []
    diverse = []
    redundancy = np.zeros(len(pool))
    for step in range(4):
        gains = [sum(weights[t] for t in sorted(remaining.intersection(terms)))
                 for _, terms, _ in documents]
        best = max((j for j in range(len(pool)) if j not in coverage),
                   key=lambda j: (gains[j], bm[j], cosine[j]))
        coverage.append(best)
        remaining.difference_update(documents[best][1])
        mmr = CONFIG["mmr"] * cosine - (1 - CONFIG["mmr"]) * redundancy
        mmr[diverse] = -np.inf
        best = int(np.argmax(mmr))
        diverse.append(best)
        redundancy = similarity[best].copy() if step == 0 else np.maximum(redundancy, similarity[best])

    result = {}
    for arm, indices in zip(("C1","C2","C3","C4"), (dense[:4], fused[:4], coverage, diverse)):
        selected = []
        remaining = set(bigrams(row["source_zh"]))
        for pos, j in enumerate(indices):
            terms = remaining.intersection(documents[j][1])
            gain = sum(weights[t] for t in sorted(terms))
            remaining.difference_update(terms)
            penalty = max((similarity[j, m] for m in indices[:pos]), default=0.)
            scores = dict(C1=cosine[j], C2=hybrid[j], C3=gain,
                          C4=CONFIG["mmr"]*cosine[j] - (1-CONFIG["mmr"])*penalty)
            selected.append((pool[j], float(scores[arm])))
        result[arm] = selected
    return result


def make_jobs(rows, pool, vectors):
    matrix = vectors[len(rows):]
    similarity = matrix @ matrix.T
    scores = vectors[:len(rows)] @ matrix.T
    index = build_bm25(pool)
    jobs = []
    for row, cosine in zip(rows, scores):
        for arm, ex in select(row, pool, index, cosine, similarity).items():
            assert len({item["id"] for item, _ in ex}) == 4
            messages = [dict(role="system", content=SYSTEM),
                        dict(role="user", content=few_shot_prompt(row["source_zh"], ex))]
            jobs.append((row, arm, ex, messages))
    return jobs

hashes={'development_inputs.jsonl': '67bd52a04169d40a60bbe0599675d147b6ef937069829f85b33834880fcea346', 'example_pool.jsonl': 'd4fcb041fbe07648560880f0afda7dce2ace39537ee02628f7b0b38858950e38'}

base = Path(__file__).resolve().parent
data = Path(__file__).resolve().parents[3] / "data/reconstructed_v3"
parser = argparse.ArgumentParser()
parser.add_argument('--model',default='../../../models/Qwen3-8B')
parser.add_argument('--encoder', default=CONFIG['encoder'])
parser.add_argument('--dry-run',action='store_true')
parser.add_argument('--smoke',action='store_true')
args = parser.parse_args()
inputs,examples = [data/name for name in hashes]
assert all(hashlib.sha256((data/name).read_bytes()).hexdigest()==h for name,h in hashes.items())
rows = read_jsonl(inputs)
pool = sorted(read_jsonl(examples),key=lambda r:r['id'])
assert len(by_id(rows))==100 and len(by_id(pool))==1000
assert not by_id(rows).keys() & by_id(pool).keys()
assert all(set(r)=={'id','source_zh'} for r in rows)
vectors, revision = encode(rows + pool, args.encoder)
jobs = make_jobs(rows, pool, vectors)
print('Verified 100 inputs, 1000 examples, 400 prompts')
if args.dry_run:
    raise SystemExit(0)
settings,generate=transformers_backend(args)
settings.update(retrieval=CONFIG, encoder_path=args.encoder, revision=revision, k=4,seed=42,data_sha256=hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
out=base/'v3_dev_c1_c4.jsonl'
previous=read_jsonl(out) if out.exists() else []
if len(previous)>400:raise ValueError('Unexpected output length')
for n,(row,arm,ex,messages) in enumerate(jobs[:4] if args.smoke else jobs):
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
