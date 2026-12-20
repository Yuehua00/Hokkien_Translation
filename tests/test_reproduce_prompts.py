"""Check that src/run.py rebuilds every stored prompt, example order and retrieval score.

Usage: python tests/test_reproduce_prompts.py
Needs no GPU and only the standard library. Group C and the tuning runs are not covered.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import RESULTS, read_json, read_jsonl  # noqa: E402
from run import CONFIG, make_jobs  # noqa: E402

FILES = {"A": "v3_dev_a0_a2", "B": "v3_dev_b0_b2", "D": "v3_dev_d1_d3", "E": "v3_dev_e1_e3",
         "F": "v3_dev_f1_f4", "G": "v3_dev_g0_g4_*", "H": "v3_dev_h1_h4_*", "R": "v3_dev_r0_r4_*",
         "S": "queue_results", "T": "v3_test_t0_t7_*"}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check(item):
    name, experiment = item
    jobs = {(job["arm"], job["id"]): job for job, _ in make_jobs(experiment)}
    files = sorted(RESULTS.glob(FILES[name] + ".jsonl"))
    require(files, f"{name}: no stored results")
    seen, total = set(), 0
    for path in files:
        for row in read_jsonl(path):
            key = row["arm"], row["id"]
            job, where = jobs[key], f"{path.name} {key}"
            require(row["messages"] == job["messages"], f"messages differ: {where}")
            require(row["example_ids"] == job["example_ids"], f"examples differ: {where}")
            old, new = ([s for s in r["retrieval_scores"] if s is not None] for r in (row, job))
            require(len(old) == len(new) and all(abs(a - b) < 1e-9 for a, b in zip(old, new)),
                    f"scores differ: {where}")
            seen.add(key)
            total += 1
    return f"{name}: {total} stored rows match, {len(seen)}/{len(jobs)} prompts covered, {len(files)} files"


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as executor:
        for line in executor.map(check, read_json(CONFIG).items()):
            print(line, flush=True)
