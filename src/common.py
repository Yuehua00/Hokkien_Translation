"""Shared paths and JSONL helpers."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/v3"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def append_row(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as sink:
        sink.write(json.dumps(row, ensure_ascii=False) + "\n")
