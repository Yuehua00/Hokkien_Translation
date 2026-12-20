"""Validate the final splits and export data, inference inputs, and references."""

import hashlib
import json
import platform
import unicodedata
from itertools import combinations

import numpy
import pyarrow
import rapidfuzz
from rapidfuzz import fuzz, process

from finalize_pool import DATA, SPLITS, pd, read, require


def normalize(text, strip_punctuation=False):
    return "".join(
        char for char in unicodedata.normalize("NFC", text)
        if not char.isspace()
        and not (strip_punctuation and unicodedata.category(char).startswith("P"))
    )


def validate_split(name, frame, expected):
    require(len(frame) == expected, f"{name}: wrong row count")
    require(frame["id"].notna().all(), f"{name}: missing ID")
    ids = frame["id"].astype(str)
    require(ids.str.strip().ne("").all() and ids.is_unique, f"{name}: invalid IDs")
    require(frame[["source_zh", "target_nan"]].notna().all().all(), f"{name}: missing text")
    sources = frame["source_zh"].map(normalize)
    targets = frame["target_nan"].map(normalize)
    source_keys = frame["source_zh"].map(lambda value: normalize(value, True))
    require(sources.ne("").all() and targets.ne("").all(), f"{name}: empty text")
    require(source_keys.ne("").all() and source_keys.is_unique, f"{name}: invalid source keys")
    return sources.tolist(), targets.tolist(), source_keys.tolist()


def overlap(left, right):
    left_sources, left_targets, left_keys = left
    right_sources, right_targets, right_keys = right
    return {
        "source_exact": len(set(left_sources) & set(right_sources)),
        "target_exact": len(set(left_targets) & set(right_targets)),
        "source_substring": sum(any(x in y or y in x for y in right_sources) for x in left_sources),
        "source_no_punctuation_substring": sum(any(x in y or y in x for y in right_keys) for x in left_keys),
        "source_fuzzy": sum(
            process.extractOne(x, right_keys, scorer=fuzz.partial_ratio, score_cutoff=80) is not None
            for x in left_keys if len(x) >= 6
        ),
    }


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def jsonl(frame):
    return "".join(
        json.dumps(record, ensure_ascii=False) + "\n"
        for record in frame.to_dict(orient="records")
    ).encode("utf-8")


def main():
    test_path = DATA / "raw" / "icorpus-100" / "test.parquet"
    input_paths = [
        SPLITS / "example_pool_final.csv",
        SPLITS / "dev_final.csv",
        test_path,
    ]
    pool = read(input_paths[0])
    require(pool["pool_review_decision"].eq("keep").all(), "Pool contains unapproved rows")
    dev = read(input_paths[1])
    test = pd.read_parquet(test_path, columns=["ID", "ZH", "HAN"])
    fields = ["id", "source_zh", "target_nan"]
    frames = {
        "example_pool": pool.rename(columns={"pair_id": "id"})[fields],
        "development": dev.rename(columns={"pair_id": "id"})[fields],
        "test": test.rename(columns=dict(zip(["ID", "ZH", "HAN"], fields)))[fields],
    }
    counts = {"example_pool": 1000, "development": 100, "test": 100}
    keys = {name: validate_split(name, frame, counts[name]) for name, frame in frames.items()}
    overlaps = {}
    for left, right in combinations(keys, 2):
        result = overlap(keys[left], keys[right])
        require(not any(result.values()), f"{left} vs {right}: {result}")
        overlaps[f"{left}_vs_{right}"] = result

    files = {f"{name}.jsonl": jsonl(frame) for name, frame in frames.items()}
    for name in ("development", "test"):
        frame = frames[name]
        files[f"{name}_inputs.jsonl"] = jsonl(frame[["id", "source_zh"]])
        files[f"{name}_references.jsonl"] = jsonl(frame[["id", "target_nan"]])
    manifest = {
        "sources": {
            "example_pool": {
                "url": "https://github.com/Taiwanese-Corpus/icorpus_ka1_han3-ji7",
                "license": "CC BY 4.0",
                "id_column": "pair_id",
            },
            "development": {"same_source_as": "example_pool", "id_column": "pair_id"},
            "test": {"url": "https://huggingface.co/datasets/Bohanlu/iCorpus-100", "id_column": "ID"},
        },
        "counts": counts,
        "seeds": {
            "pool_draft": 42,
            "pool_initial_review_sample": 43,
            "pool_replacement_rounds": [44, 45, 46, 47],
            "development_rounds": [42, 43, 44, 45],
        },
        "pool_review": {
            "method": "LLM-assisted review",
            "reviewed_total": 1289,
            "keep": 1000,
            "remove": 167,
            "uncertain": 122,
            "replacement_draws": [218, 58, 9, 4],
            "unused_candidates": 58410,
        },
        "rules": {
            "export_text": "Original corpus text, unchanged",
            "exact": "Unicode NFC and whitespace removal, evaluated per language",
            "substring": "Bidirectional Mandarin source substring, checked with and without Unicode punctuation",
            "fuzzy": "RapidFuzz partial_ratio >= 80, trimmed source key length >= 6 on the candidate side",
            "inference": "Use development_inputs.jsonl or test_inputs.jsonl. Read references during scoring only.",
        },
        "overlap": overlaps,
        "inputs_sha256": {
            str(path.relative_to(DATA)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in input_paths
        },
        "outputs_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": numpy.__version__,
            "pyarrow": pyarrow.__version__,
            "rapidfuzz": rapidfuzz.__version__,
            "unicode": unicodedata.unidata_version,
        },
    }
    files["manifest.json"] = json_bytes(manifest)
    for name, content in files.items():
        path = SPLITS / name
        require(not path.exists() or path.read_bytes() == content, f"Existing output differs: {path}")
    for name, content in files.items():
        path = SPLITS / name
        if not path.exists():
            with path.open("xb") as output:
                output.write(content)
    print(f"Validated and exported {counts}")


if __name__ == "__main__":
    main()
