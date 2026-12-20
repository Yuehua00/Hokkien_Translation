"""Greedy BF16 generation with local Transformers checkpoints, and resumable JSONL output."""
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

from common import append_row, read_json, read_jsonl

GENERATION_SEED = 42
MAX_NEW_TOKENS = 256
GPU_WEIGHT_GIB = 19
# Some chat templates insert the current date. A fixed date keeps prompts repeatable.
TEMPLATE_DATE = "26 Jul 2024"


def load_backend(path):
    """Return (settings, generate). Weights load lazily on the first call to generate."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not path.is_dir():
        raise SystemExit(f"Local Transformers model directory not found: {path}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Inference requires a CUDA GPU with BF16 support.")
    gpus = torch.cuda.device_count()
    if gpus > 2:
        raise SystemExit("Expose one or two GPUs, for example CUDA_VISIBLE_DEVICES=0,1")
    torch.manual_seed(GENERATION_SEED)
    family = read_json(path / "config.json")["model_type"]
    files = {file.name: file.stat() for file in sorted(path.iterdir()) if file.is_file()}
    settings = {
        "backend": "transformers",
        "family": family,
        "template": "native",
        "date_string": TEMPLATE_DATE,
        "model": str(path),
        "model_files": {n: {"bytes": s.st_size, "mtime_ns": s.st_mtime_ns} for n, s in files.items()},
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "options": {"dtype": "bfloat16", "enable_thinking": False, "do_sample": False,
                    "max_new_tokens": MAX_NEW_TOKENS},
    }
    if gpus == 2:
        import accelerate
        settings["placement"] = {"device_map": "balanced", "cap_gib": GPU_WEIGHT_GIB,
                                 "accelerate": accelerate.__version__}
    tokenizer = model = template = None

    def load():
        nonlocal tokenizer, model, template
        loader = AutoModelForCausalLM
        if family == "gemma3":
            from transformers import AutoModelForImageTextToText, AutoProcessor
            template = AutoProcessor.from_pretrained(path, local_files_only=True)
            tokenizer = template.tokenizer
            loader = AutoModelForImageTextToText
        else:
            template = tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        options = dict(dtype=torch.bfloat16, local_files_only=True)
        if gpus == 1:
            model = loader.from_pretrained(path, **options).to("cuda").eval()
            return
        limit = f"{GPU_WEIGHT_GIB}GiB"
        model = loader.from_pretrained(path, device_map="balanced", max_memory={0: limit, 1: limit},
                                       **options).eval()
        devices = {str(d).replace("cuda:", "") for d in model.hf_device_map.values()}
        if devices != {"0", "1"}:
            raise RuntimeError(f"Expected both GPUs and no CPU or disk offload, got {sorted(devices)}")

    def generate(messages):
        if model is None:
            load()
        chat = messages
        if family == "gemma3":
            chat = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
        prompt = template.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False, date_string=TEMPLATE_DATE)
        if any(m["content"] not in prompt for m in messages):
            raise ValueError("Template changed or dropped original prompt content")
        device = model.get_input_embeddings().weight.device
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        input_tokens = inputs.input_ids.shape[-1]
        config = getattr(model.config, "text_config", model.config)
        limit = getattr(config, "max_position_embeddings", None)
        if limit and input_tokens + MAX_NEW_TOKENS > limit:
            raise ValueError(f"Context overflow: {input_tokens}+{MAX_NEW_TOKENS}>{limit}")
        start = perf_counter_ns()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        tokens = output[0, input_tokens:].tolist()
        elapsed = perf_counter_ns() - start
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos or []
        raw = tokenizer.decode(tokens, skip_special_tokens=True)
        if not raw.strip():
            status = "empty"
        elif len(tokens) == MAX_NEW_TOKENS and tokens[-1] not in eos:
            status = "length"
        else:
            status = "stop"
        return {
            "translation_raw": raw,
            "translation_clean": raw.strip() if status == "stop" else "",
            "done_reason": status,
            "input_tokens": input_tokens,
            "output_tokens": len(tokens),
            "total_duration_ns": elapsed,
            "reused_from": None,
        }

    return settings, generate


def code_hash():
    """Hash the modules behind prompts and generation, so a resumed run cannot mix versions."""
    names = ("common.py", "inference.py", "prompts.py", "retrieval.py", "run.py")
    return hashlib.sha256(b"".join((Path(__file__).parent / n).read_bytes() for n in names)).hexdigest()


def run_jobs(jobs, model_path, output, extra_settings, limit=None):
    """Generate every job in order. Existing rows are validated, then skipped."""
    settings, generate = load_backend(model_path)
    settings.update(seed=GENERATION_SEED, script_sha256=code_hash(), **extra_settings)
    previous = read_jsonl(output) if output.exists() else []
    if len(previous) > len(jobs):
        raise ValueError("Existing output has more rows than this experiment")
    cache = {}
    for n, (job, retrieval) in enumerate(jobs[:limit]):
        config = dict(settings, retrieval=retrieval)
        # Identical prompts are generated once, because decoding is greedy.
        key = json.dumps(job["messages"], sort_keys=True)
        if n < len(previous):
            old = previous[n]
            if old["settings"] != config or any(old[name] != value for name, value in job.items()):
                raise ValueError(f"Existing output differs at row {n + 1}")
            cache.setdefault(key, old)
            continue
        if key in cache:
            fields = ("translation_raw", "translation_clean", "done_reason", "input_tokens", "output_tokens")
            result = {name: cache[key][name] for name in fields}
            result.update(total_duration_ns=None, reused_from=cache[key]["arm"])
        else:
            result = generate(job["messages"])
        record = dict(job, settings=config, **result)
        append_row(output, record)
        cache.setdefault(key, record)
        print(n + 1, job["arm"], job["id"], result["done_reason"], result["reused_from"] or "generated", flush=True)
    print("Records:", len(read_jsonl(output)))
