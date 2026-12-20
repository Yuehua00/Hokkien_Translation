"""Recompute the scores reported in the paper from stored model outputs.

Usage: python src/score.py [--part all|test|dev|data] [--workers 3]
Requires numpy only. Reads data/ and results/v3/, prints to stdout, writes nothing.
"""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import statistics
import sys
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/v3"
MODELS = ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen2.5-7B-Instruct",
          "gemma-3-12b-it", "Llama-3.1-8B-Instruct"]
SEEDS = (13, 21, 42, 87, 123)
BOOTSTRAP_SEED, RESAMPLES = 42, 10_000
# chrF++ orders: character 1-6 plus "word" 1-2, where every character is a word.
ORDERS = (1, 2, 3, 4, 5, 6, 1, 2)


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def normalize(text):
    return "".join(unicodedata.normalize("NFC", text or "").split())


def ngrams(text, n):
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


def counts(hypothesis, reference):
    """Return (match, hypothesis, reference) n-gram counts for n=1..6, then lengths."""
    values = []
    for n in range(1, 7):
        hyp, ref = ngrams(hypothesis, n), ngrams(reference, n)
        values += [sum((hyp & ref).values()), sum(hyp.values()), sum(ref.values())]
    return values + [len(hypothesis), len(reference)]


def chrf(total, orders=ORDERS):
    """Corpus chrF (beta=2) from summed counts. Accepts leading batch dimensions."""
    total = np.asarray(total, dtype=float)
    precision, recall = [], []
    for n in orders:
        match, hyp, ref = (total[..., 3 * (n - 1) + j] for j in range(3))
        precision.append(match / np.maximum(hyp, 1e-16))
        recall.append(match / np.maximum(ref, 1e-16))
    p, r = np.mean(precision, axis=0), np.mean(recall, axis=0)
    return 100 * 5 * p * r / np.maximum(4 * p + r, 1e-16)


def bleu(total):
    """Corpus character BLEU-4, brevity penalty, no smoothing."""
    if min(total[0], total[3], total[6], total[9]) == 0:
        return 0.0
    log_precision = np.mean([np.log(total[3 * k] / total[3 * k + 1]) for k in range(4)])
    return float(100 * np.exp(log_precision + min(0, 1 - total[19] / total[18])))


def similarity(a, b):
    """Normalized indel similarity, equal to rapidfuzz.fuzz.ratio."""
    row = [0] * (len(b) + 1)
    for x in a:
        diagonal = 0
        for j, y in enumerate(b, 1):
            above = row[j]
            row[j] = diagonal + 1 if x == y else max(above, row[j - 1])
            diagonal = above
    return 200 * row[-1] / (len(a) + len(b))


def hypotheses(rows):
    """Truncated and empty outputs are scored as empty translations."""
    return {str(r["id"]): normalize(r["translation_clean"]) if r["done_reason"] == "stop" else ""
            for r in rows}


def by_arm(path):
    grouped = defaultdict(list)
    for row in read_jsonl(path):
        grouped[row["arm"]].append(row)
    return grouped


def lexicons():
    """The fixed diagnostic word lists are documented in v3_results.md, Section 10."""
    text = (ROOT / "v3_results.md").read_text(encoding="utf-8")
    return tuple(re.search(title + r"\n\n(.+)\n", text).group(1).split()
                 for title in ("台語特徵詞", "華語觀察詞"))


def score_test_model(model):
    test = read_jsonl(ROOT / "data/independent_v2/test.jsonl")
    ids = [str(r["id"]) for r in test]
    source = {str(r["id"]): normalize(r["source_zh"]) for r in test}
    reference = {str(r["id"]): normalize(r["target_nan"]) for r in test}
    grouped = by_arm(RESULTS / f"v3_test_t0_t7_{model}_dual.jsonl")
    outputs = {arm: hypotheses(rows) for arm, rows in sorted(grouped.items())}
    for arm, rows in grouped.items():
        if len(rows) != len(ids) or set(outputs[arm]) != set(ids):
            raise ValueError(f"{model} {arm}: incomplete results")
    stats = {arm: np.array([counts(o[i], reference[i]) for i in ids]) for arm, o in outputs.items()}
    lines = [f"\n## {model}"]
    for arm, s in stats.items():
        truncated = sum(r["done_reason"] == "length" for r in grouped[arm])
        lines.append(f"{arm}  chrF++ {chrf(s.sum(0)):.2f}  BLEU-4 {bleu(s.sum(0)):.2f}  truncated {truncated}")

    # Paired bootstrap over source groups, in order of first appearance.
    order = {g: n for n, g in enumerate(dict.fromkeys(r["group_id"] for r in test))}
    index = [order[r["group_id"]] for r in test]
    size = len(order)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, size, (RESAMPLES, size))
    weights = np.stack([np.bincount(d, minlength=size) for d in draws])
    for high, low in (("T6", "T5"), ("T3", "T2")):
        resampled = []
        for arm in (high, low):
            group_totals = np.zeros((size, 20))
            np.add.at(group_totals, index, stats[arm])
            resampled.append(chrf(weights @ group_totals))
        delta = resampled[0] - resampled[1]
        observed = chrf(stats[high].sum(0)) - chrf(stats[low].sum(0))
        tail = min((delta <= 0).sum(), (delta >= 0).sum())
        p = min(1.0, 2 * (int(tail) + 1) / (RESAMPLES + 1))
        lo, hi = np.percentile(delta, [2.5, 97.5])
        lines.append(f"{high}-{low}  delta {observed:.3f}  95% CI [{lo:.2f}, {hi:.2f}]  p {p:.5f}")

    ranked = np.argsort([similarity(source[i], reference[i]) for i in ids], kind="stable")
    for name, part in zip(("low", "middle", "high"), np.split(ranked, 3)):
        copied = chrf(np.sum([counts(source[ids[j]], reference[ids[j]]) for j in part], axis=0))
        pair = " / ".join(f"{chrf(stats[a][part].sum(0)):.2f}" for a in ("T5", "T6"))
        lines.append(f"similarity {name}: copy {copied:.2f}  T5 / T6 {pair}")

    hokkien, mandarin = lexicons()
    targets = [(i, w) for i in ids for w in hokkien if w in reference[i] and w not in source[i]]
    residue = [(i, w) for i in ids for w in mandarin if w in source[i] and w not in reference[i]]
    for arm in ("T5", "T6"):
        o = outputs[arm]
        hit = sum(w in o[i] for i, w in targets)
        kept = sum(w in o[i] for i, w in residue)
        lines.append(f"{arm}  Hokkien hits {hit}/{len(targets)} ({100 * hit / len(targets):.1f}%)  "
                     f"Mandarin residue {kept}/{len(residue)} ({100 * kept / len(residue):.1f}%)  "
                     f"source copies {sum(o[i] == source[i] for i in ids)}")
    both = [n for n, i in enumerate(ids) if outputs["T5"][i] and outputs["T6"][i]]
    subset = chrf(stats["T6"][both].sum(0)) - chrf(stats["T5"][both].sum(0))
    same = sum(outputs["T5"][ids[n]] == outputs["T6"][ids[n]] for n in both)
    lines.append(f"both completed {len(both)}  identical {same}  delta {subset:.2f}")
    return "\n".join(lines)


def score_dev_file(path):
    """Score every complete arm of one development file (R arms use Mandarin references)."""
    dev = read_jsonl(ROOT / "data/reconstructed_v3/development.jsonl")
    side = "source_zh" if "_r0_r4_" in path.name else "target_nan"
    reference = {str(r["id"]): normalize(r[side]) for r in dev}
    lines = [f"\n## {path.name}"]
    for arm, rows in by_arm(path).items():
        o = hypotheses(rows)
        if set(o) != set(reference):
            lines.append(f"{arm}  skipped, {len(o)} of {len(reference)} sentences stored")
            continue
        s = np.sum([counts(o[i], reference[i]) for i in reference], axis=0)
        failed = sum(r["done_reason"] != "stop" for r in rows)
        lines.append(f"{arm}  chrF++ {chrf(s):.2f}  BLEU-4 {bleu(s):.2f}  failed {failed}")
    return "\n".join(lines)


def score_seeds():
    """Merge queue output with earlier identical-prompt results, as the queue runner specifies."""
    script = ROOT / "archive/experiments/v3_queue/v3_queue/run_queue.py"
    tree = ast.parse(script.read_text(encoding="utf-8"))
    prior = next(ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PRIOR")
    earlier = {name: {arm: hypotheses(rows) for arm, rows in by_arm(RESULTS / f"v3_dev_{name}.jsonl").items()}
               for name in ("a0_a2", "d1_d3", "e1_e3", "f1_f4")}
    outputs = {arm: hypotheses(rows) for arm, rows in by_arm(RESULTS / "queue_results.jsonl").items()}
    outputs["S1_42"], outputs["S3_42"] = earlier["a0_a2"]["A1"], earlier["e1_e3"]["E3_shuffle"]
    for (arm, i), (name, old) in prior.items():
        if str(i) not in outputs[arm]:
            outputs[arm][str(i)] = earlier[name][old][str(i)]
    reference = {str(r["id"]): normalize(r["target_nan"])
                 for r in read_jsonl(ROOT / "data/reconstructed_v3/development.jsonl")}
    lines = ["\n## Multi-seed controls (Qwen3-8B)"]
    for group, label in (("S1", "random 4"), ("S2", "random 32"), ("S3", "shuffled 4"), ("S4", "shuffled 32")):
        values = []
        for seed in SEEDS:
            o = outputs[f"{group}_{seed}"]
            if set(o) != set(reference):
                raise ValueError(f"{group}_{seed}: incomplete results")
            values.append(float(chrf(np.sum([counts(o[i], reference[i]) for i in reference], axis=0))))
        lines.append(f"{label}  {statistics.mean(values):.2f} +/- {statistics.stdev(values):.2f}  "
                     + " ".join(f"{v:.2f}" for v in values))
    return "\n".join(lines)


def describe_data():
    """Source lengths, example term weights, and overlap between the two retrievers."""
    def terms(text):
        chars = "".join(c for c in normalize(text) if not unicodedata.category(c).startswith("P"))
        return {chars[i:i + 2] for i in range(len(chars) - 1)}

    lines = ["\n# Data and term weights"]
    for name in ("reconstructed_v3/example_pool", "reconstructed_v3/development", "independent_v2/test", "splits/test"):
        rows = read_jsonl(ROOT / f"data/{name}.jsonl")
        n = [len(normalize(r["source_zh"])) for r in rows]
        ratio = statistics.mean(similarity(normalize(r["source_zh"]), normalize(r["target_nan"])) for r in rows)
        lines.append(f"{name}  n {len(n)}  mean {statistics.mean(n):.2f}  median {statistics.median(n)}  "
                     f"min {min(n)}  max {max(n)}  similarity {ratio:.2f}")
    df, changed = Counter(), Counter()
    for row in read_jsonl(ROOT / "data/reconstructed_v3/example_pool.jsonl"):
        source = terms(row["source_zh"])
        df.update(source)
        changed.update(source - terms(row["target_nan"]))
    for term in ("現在", "沒有", "許多", "自己", "台灣", "不過", "表示", "學生", "警方", "民眾"):
        lines.append(f"{term}  d {df[term]}  c {changed[term]}  p {(changed[term] + 1) / (df[term] + 2):.2f}")
    arms = by_arm(RESULTS / "v3_test_t0_t7_Qwen3-14B_dual.jsonl")
    for low, high in (("T2", "T3"), ("T5", "T6")):
        first = {r["id"]: set(r["example_ids"]) for r in arms[low]}
        shared = statistics.mean(len(first[r["id"]] & set(r["example_ids"])) for r in arms[high])
        filled = [sum(min(r["retrieval_scores"]) <= 0 for r in arms[a]) for a in (low, high)]
        lines.append(f"{low}/{high}  mean shared examples {shared:.2f}  queries with zero-score examples {filled}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["all", "test", "dev", "data"], default="all")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with ProcessPoolExecutor(args.workers) as pool:
        if args.part in ("all", "test"):
            test = read_jsonl(ROOT / "data/independent_v2/test.jsonl")
            s = np.sum([counts(normalize(r["source_zh"]), normalize(r["target_nan"])) for r in test], axis=0)
            print(f"# Independent test\nT7 source copy  chrF++ {chrf(s):.2f}  BLEU-4 {bleu(s):.2f}")
            for text in pool.map(score_test_model, MODELS):
                print(text, flush=True)
        if args.part in ("all", "dev"):
            print("\n# V3 development")
            dev = read_jsonl(ROOT / "data/reconstructed_v3/development.jsonl")
            s = np.sum([counts(normalize(r["source_zh"]), normalize(r["target_nan"])) for r in dev], axis=0)
            print(f"source copy  chrF++ {chrf(s):.2f}  BLEU-4 {bleu(s):.2f}")
            files = sorted(RESULTS.glob("v3_dev_*.jsonl")) + sorted(RESULTS.glob("tuning_*.jsonl"))
            for text in pool.map(score_dev_file, files):
                print(text, flush=True)
            print(score_seeds())
        if args.part in ("all", "data"):
            print(describe_data())


if __name__ == "__main__":
    main()
