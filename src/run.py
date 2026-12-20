"""Run one experiment group defined in configs/experiments.json.

Usage: python src/run.py --experiment T --dry-run
       CUDA_VISIBLE_DEVICES=0,1 python src/run.py --experiment T --model models/Qwen3-14B
"""
import argparse
import hashlib
from pathlib import Path

from common import ROOT, read_json, read_jsonl
from prompts import build_messages
from retrieval import BM25_B, BM25_K1, Retriever

CONFIG = ROOT / "configs/experiments.json"
POOL = ROOT / "data/reconstructed_v3/example_pool.jsonl"
DEFAULT_SEED = 42


def load_rows(path, **fields):
    """Read id plus the requested fields only, so input references never reach the prompts."""
    rows = [{"id": r["id"], **{name: r[key] for name, key in fields.items()}} for r in read_jsonl(path)]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs: {path}")
    return rows


def make_jobs(experiment):
    """Return [(job, retrieval settings)], ordered by sentence and then by arm."""
    prompt = experiment.get("prompt", "original")
    source, target = ("target_nan", "source_zh") if prompt == "reverse" else ("source_zh", "target_nan")
    rows = load_rows(ROOT / "data" / experiment["data"], source=source)
    pool = sorted(load_rows(POOL, source=source, target=target), key=lambda r: r["id"])
    if {r["id"] for r in rows} & {r["id"] for r in pool}:
        raise ValueError("Inputs overlap the example pool")
    retriever = Retriever(pool)
    jobs = []
    for row in rows:
        for arm, spec in experiment["arms"].items():
            method, k, seed = spec["method"], spec["k"], spec.get("seed", DEFAULT_SEED)
            examples = retriever.select(row, method, k, seed)
            if len({e["id"] for e, _ in examples}) != k:
                raise ValueError("Invalid retrieval count")
            job = {
                "id": row["id"],
                "source_nan" if prompt == "reverse" else "source_zh": row["source"],
                "arm": arm,
                "messages": build_messages(row["source"], examples, prompt),
                "example_ids": [e["id"] for e, _ in examples],
                "retrieval_scores": [score for _, score in examples],
            }
            jobs.append((job, {"method": method, "k": k, "seed": seed, "k1": BM25_K1, "b": BM25_B}))
    return jobs


def main():
    experiments = read_json(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=list(experiments), required=True)
    parser.add_argument("--model", type=Path, help="local checkpoint directory")
    parser.add_argument("--dry-run", action="store_true", help="build prompts without loading a model")
    parser.add_argument("--smoke", action="store_true", help="stop after the first sentence")
    args = parser.parse_args()
    if not args.dry_run and not args.model:
        parser.error("--model is required for inference")
    experiment = experiments[args.experiment]
    jobs = make_jobs(experiment)
    print(f"{args.experiment}: {experiment['description']}, {len(experiment['arms'])} arms, {len(jobs)} prompts")
    if args.dry_run:
        return
    from inference import run_jobs
    model = args.model.resolve()
    output = ROOT / "results/runs" / f"{args.experiment}_{model.name}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = (ROOT / "data" / experiment["data"], POOL)
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    run_jobs(jobs, model, output, {"data_sha256": hashes},
             limit=len(experiment["arms"]) if args.smoke else None)


if __name__ == "__main__":
    main()
