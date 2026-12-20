"""Find exact Mandarin dictionary matches using only inference inputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata
from xml.etree import ElementTree
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent.parent
DICTIONARY = ROOT / "data/raw/kautian.ods"
NAMESPACES = {
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}
TABLE = "{" + NAMESPACES["table"] + "}"
FIELDS = ["華語詞目id", "華語詞目", "腔", "漢字", "羅馬字"]


def normalize(text):
    return "".join(unicodedata.normalize("NFC", text).split())


def read_cells(row):
    cells = []
    for cell in row:
        text = "\n".join("".join(p.itertext()) for p in cell.findall("text:p", NAMESPACES))
        width = int(cell.get(TABLE + "number-columns-repeated", "1"))
        remaining = len(FIELDS) - len(cells)
        cells.extend([text] * min(width, remaining))
        if len(cells) == len(FIELDS):
            break
    return cells


def load_dictionary(path):
    with ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("content.xml"))
    sheets = root.findall(".//table:table", NAMESPACES)
    sheet = next((item for item in sheets if item.get(TABLE + "name") == "詞彙比較"), None)
    if sheet is None:
        raise ValueError("ODS is missing the 詞彙比較 worksheet")
    header, *rows = sheet.findall("table:table-row", NAMESPACES)
    if read_cells(header) != FIELDS:
        raise ValueError("Unexpected 詞彙比較 columns")

    entries = defaultdict(dict)
    for row in rows:
        cells = read_cells(row)
        if len(cells) != len(FIELDS):
            continue
        _, mandarin, dialect, han, romanization = cells
        key = normalize(mandarin)
        if len(key) < 2 or not han.strip():
            continue
        entries[key].setdefault(han, set()).add((mandarin, dialect, romanization))
    if not entries:
        raise ValueError("No dictionary keys have at least two characters")
    return {
        key: [
            {
                "target_nan": han,
                "forms": [
                    {"dictionary_source_zh": zh, "dialect": dialect, "romanization": romanization}
                    for zh, dialect, romanization in sorted(forms)
                ],
            }
            for han, forms in sorted(candidates.items())
        ]
        for key, candidates in entries.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dictionary", type=Path, default=DICTIONARY)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dictionary = load_dictionary(args.dictionary)
    keys = sorted(dictionary, key=lambda key: (-len(key), key))
    matcher = re.compile("|".join(map(re.escape, keys)))
    output = []
    ids = set()
    with args.inputs.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            if set(item) != {"id", "source_zh"}:
                raise ValueError("Use a source-only input JSONL with id and source_zh")
            source_key = normalize(item["source_zh"])
            if item["id"] in ids or not source_key:
                raise ValueError(f"Duplicate ID or empty source: {item['id']}")
            ids.add(item["id"])
            hits = [
                {
                    "matched_zh": match.group(),
                    "start_normalized": match.start(),
                    "end_normalized": match.end(),
                    "candidates": dictionary[match.group()],
                }
                for match in matcher.finditer(source_key)
            ]
            output.append({**item, "hits": hits})
    if not output:
        raise ValueError("No inference inputs")
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output).encode("utf-8")
    if args.output.exists():
        if args.output.read_bytes() != content:
            raise ValueError(f"Existing output differs: {args.output}")
    else:
        with args.output.open("xb") as destination:
            destination.write(content)
    covered = sum(bool(row["hits"]) for row in output)
    hits = sum(len(row["hits"]) for row in output)
    print(f"Dictionary keys: {len(dictionary)}; covered: {covered}/{len(output)}; hits: {hits}")


if __name__ == "__main__":
    main()
