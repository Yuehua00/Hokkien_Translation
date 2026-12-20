"""Run paired A0/A3 translations with Ollama or local Transformers weights."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter_ns
import unicodedata
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
INPUTS = SPLITS / "development_inputs.jsonl"
REFERENCES = SPLITS / "development_references.jsonl"
HITS = ROOT / "results" / "development_dictionary_hits_expanded.jsonl"
QWEN_PATH = ROOT / "models" / "Qwen3-8B"
DEFAULT_IDS = (12440, 34161, 36045, 10649, 18074, 5270, 1143, 27280, 9832, 61690, 25431)
SYSTEM = (
    "你是華語至臺灣台語的翻譯者。將給定的華語原文譯為以漢字為主的臺灣台語，"
    "保留專名、數字、否定和原意。只輸出譯文，不加說明。"
)
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 256}
APPROVED_GLOSS_PAIRS = {
    ("過世", "過身"),
    ("自己", "家己"),
    ("之後", "了後"),
    ("詐騙", "拐騙"),
}
HAN_RUN = re.compile(r"[\u3400-\u9fff]+")
TITLE = re.compile(r".*(?:研究員|領導人|發言人|檢察官|執行長|董事長|秘書長|理事長)$")
PLACE = re.compile(r".{2,}(?:河|溪|江|湖|山|島|港|市|縣|鄉|鎮|村|里)$")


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
        return {"A0": plain, "A3": plain}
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
    return {"A0": plain, "A3": "\n".join([plain, "", context, *hints])}


def exact_candidate_forms(hits, translation):
    text = "".join(translation.split())
    return [
        {"matched_zh": hit["matched_zh"], "target_nan": word}
        for hit in hits
        for word in dict.fromkeys(candidate["target_nan"] for candidate in hit["candidates"])
        if word and "".join(word.split()) in text
    ]


def whitelist_hits(hits):
    filtered = []
    for hit in hits:
        candidates = [
            candidate for candidate in hit["candidates"]
            if candidate["direct_forms"]
            or (hit["matched_zh"], candidate["target_nan"]) in APPROVED_GLOSS_PAIRS
        ]
        if candidates:
            filtered.append({**hit, "candidates": candidates})
    return filtered


def protected_name_hits(source, hits):
    # Offsets use the same NFC, whitespace-free text as dictionary retrieval.
    offset = 0
    spans = []
    for token in unicodedata.normalize("NFC", source).split():
        for match in HAN_RUN.finditer(token):
            if TITLE.fullmatch(match.group()) or PLACE.fullmatch(match.group()):
                spans.append((offset + match.start(), offset + match.end()))
        offset += len(token)

    filtered = []
    for hit in hits:
        start, end = hit["start_normalized"], hit["end_normalized"]
        cuts_name = any(
            start < right and left < end and not (start <= left and right <= end)
            for left, right in spans
        )
        candidates = hit["candidates"]
        if cuts_name:
            candidates = [candidate for candidate in candidates if candidate["direct_forms"]]
        if candidates:
            filtered.append({**hit, "candidates": candidates})
    return filtered


def heldout_ids(lexicon, smoke_ids):
    remaining = sorted(lexicon.keys() - set(smoke_ids), key=int)
    affected = [
        key for key in remaining
        if whitelist_hits(lexicon[key]["hits"]) != lexicon[key]["hits"]
    ]
    approved = [
        key for key in remaining
        if any(
            (hit["matched_zh"], candidate["target_nan"]) in APPROVED_GLOSS_PAIRS
            for hit in lexicon[key]["hits"] for candidate in hit["candidates"]
        )
    ]
    return list(dict.fromkeys(approved + affected))[:12]


def api(base_url, endpoint, body=None, timeout=120):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    request = Request(base_url.rstrip("/") + endpoint, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def append_row(path, row):
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(row, ensure_ascii=False) + "\n")


def ollama_backend(args):
    name = args.model or "gemma4:31b"
    installed = api(args.ollama_url, "/api/tags", timeout=10)["models"]
    model = next((entry for entry in installed if entry["name"] == name), None)
    if model is None:
        raise SystemExit(f"{name} is not already installed at {args.ollama_url}.")

    def generate(messages):
        return api(args.ollama_url, "/api/chat", {
            "model": name,
            "messages": messages,
            "options": OPTIONS,
            "stream": False,
            "think": False,
        })

    return {"model": model["name"], "digest": model["digest"], "options": OPTIONS}, generate


def transformers_backend(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = (Path(args.model) if args.model else QWEN_PATH).resolve()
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--backend", choices=("ollama", "transformers"), default="ollama")
    parser.add_argument("--model", help="Ollama model tag or local Transformers model directory")
    parser.add_argument("--ids", nargs="+", help="Development IDs for a custom paired smoke set")
    parser.add_argument("--heldout", action="store_true", help="Use 12 other development rows selected by dictionary matches")
    parser.add_argument("--gloss-whitelist", action="store_true", help="Restrict gloss-derived candidates to approved pairs")
    parser.add_argument("--protect-names", action="store_true", help="Filter gloss hits that partly overlap a recognized title or place")
    parser.add_argument("--a3-prompt", choices=("original", "contextual"), default="original")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Validate data without loading model dependencies")
    args = parser.parse_args()
    if args.heldout and args.ids:
        parser.error("--heldout and --ids cannot be combined")
    if args.gloss_whitelist and args.protect_names:
        parser.error("Choose one dictionary filter for this comparison")

    inputs = by_id(read_jsonl(INPUTS))
    lexicon = by_id(read_jsonl(HITS))
    refs = by_id(read_jsonl(REFERENCES))
    if len(inputs) != 100 or inputs.keys() != lexicon.keys() or inputs.keys() != refs.keys():
        raise ValueError("Development inputs, dictionary hits, and references must share the same 100 IDs")
    for id, row in inputs.items():
        if (
            set(row) != {"id", "source_zh"}
            or set(refs[id]) != {"id", "target_nan"}
            or row["source_zh"] != lexicon[id]["source_zh"]
        ):
            raise ValueError(f"Unexpected schema or mismatched source for ID {id}")
    smoke_ids = [str(id) for id in DEFAULT_IDS]
    smoke_ids.append(next(id for id in inputs if not lexicon[id]["hits"]))
    if args.heldout:
        selected = heldout_ids(lexicon, smoke_ids)
        if len(selected) != 12:
            raise ValueError("Expected 12 held-out development rows")
    elif args.ids:
        selected = args.ids
    else:
        selected = smoke_ids
    if len(set(selected)) != len(selected) or not set(selected) <= inputs.keys():
        raise ValueError("Specify distinct development IDs")
    active_hits = {}
    for id in selected:
        hits = lexicon[id]["hits"]
        if args.gloss_whitelist:
            hits = whitelist_hits(hits)
        elif args.protect_names:
            hits = protected_name_hits(inputs[id]["source_zh"], hits)
        active_hits[id] = hits
    with_hints = sum(bool(hits) for hits in active_hits.values())
    if args.dry_run:
        print(f"Validated {len(inputs)} development rows. Selected {len(selected)} IDs: {', '.join(selected)}")
        print(f"With dictionary hits: {with_hints}; without: {len(selected) - with_hints}")
        return

    if args.backend == "transformers":
        backend_settings, generate = transformers_backend(args)
        default_output = "smoke_a0_a3_qwen3_8b.jsonl"
    else:
        backend_settings, generate = ollama_backend(args)
        default_output = "smoke_a0_a3.jsonl"
    if args.a3_prompt == "contextual":
        default_output = default_output.replace(".jsonl", "_contextual.jsonl")
        backend_settings["a3_prompt"] = args.a3_prompt
    if args.gloss_whitelist:
        default_output = default_output.replace(".jsonl", "_gloss_whitelist.jsonl")
        backend_settings["approved_gloss_pairs"] = [list(pair) for pair in sorted(APPROVED_GLOSS_PAIRS)]
    if args.protect_names:
        default_output = default_output.replace(".jsonl", "_protect_names.jsonl")
        backend_settings["protected_name_patterns"] = [TITLE.pattern, PLACE.pattern]
    if args.heldout:
        default_output = default_output.replace(".jsonl", "_heldout.jsonl")
    output = args.output or ROOT / "results" / default_output
    settings = {
        **backend_settings,
        "system": SYSTEM,
        "dictionary_sha256": hashlib.sha256(HITS.read_bytes()).hexdigest(),
        "selected_ids": selected,
    }
    previous = read_jsonl(output) if output.exists() else []
    completed = {(str(row["id"]), row["arm"]): row for row in previous}
    if len(completed) != len(previous) or any(row["settings"] != settings for row in previous):
        raise ValueError("Existing output does not match the selected IDs, model, or configuration")
    failures = sum(row.get("status", "ok") != "ok" for row in previous)
    for id in selected:
        item = inputs[id]
        hits = active_hits[id]
        for arm, prompt in prompts(item["source_zh"], hits, args.a3_prompt).items():
            if (id, arm) in completed:
                if completed[(id, arm)]["prompt"] != prompt:
                    raise ValueError(f"Existing prompt differs for {arm} ID {id}")
                continue
            response = generate([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
            raw = response["message"]["content"]
            done_reason = response.get("done_reason")
            if done_reason == "length":
                status = "truncated"
            elif not raw.strip():
                status = "empty"
            else:
                status = "ok"
            if status != "ok":
                failures += 1
            append_row(output, {
                "id": item["id"],
                "arm": arm,
                "source_zh": item["source_zh"],
                "reference_nan": refs[id]["target_nan"],
                "prompt": prompt,
                "translation_raw": raw,
                "translation_clean": raw.strip() if status == "ok" else "",
                "status": status,
                "done_reason": done_reason,
                "dictionary_hits": hits,
                "candidate_form_matches": exact_candidate_forms(hits, raw) if status == "ok" else [],
                "input_tokens": response.get("prompt_eval_count"),
                "output_tokens": response.get("eval_count"),
                "total_duration_ns": response.get("total_duration"),
                "settings": settings,
            })
            print(f"{arm} {id} {status}", flush=True)
    print(f"Finished {2 * len(selected)} records; failures: {failures}")


if __name__ == "__main__":
    main()
