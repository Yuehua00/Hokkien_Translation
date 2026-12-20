"""Evaluate an exact-match dictionary expanded with short Mandarin glosses."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from dictionary_lookup import DICTIONARY, NAMESPACES, ROOT, TABLE, load_dictionary, normalize


CJK_HEADWORD = re.compile(r"[\u3400-\u9fff]+")
SHORT_GLOSS = re.compile(r"[\u3400-\u9fff]{2,5}")
NUMERIC_VALUE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}value"


def read_columns(sheet, width):
    for row in sheet.findall("table:table-row", NAMESPACES):
        values = []
        for cell in row:
            paragraphs = cell.findall("text:p", NAMESPACES)
            value = " ".join("".join(p.itertext()) for p in paragraphs)
            value = value or cell.get(NUMERIC_VALUE, "")
            repeat = int(cell.get(TABLE + "number-columns-repeated", "1"))
            values.extend([value] * min(repeat, width - len(values)))
            if len(values) == width:
                break
        yield values + [""] * (width - len(values))


def load_glosses():
    with ZipFile(DICTIONARY) as archive:
        root = ElementTree.fromstring(archive.read("content.xml"))
    sheets = {
        sheet.get(TABLE + "name"): sheet
        for sheet in root.findall(".//table:table", NAMESPACES)
    }
    heads = read_columns(sheets["詞目"], 3)
    senses = read_columns(sheets["義項"], 4)
    if next(heads) != ["詞目id", "詞目類型", "漢字"]:
        raise ValueError("Unexpected 詞目 columns")
    if next(senses) != ["詞目id", "義項id", "詞性", "解說"]:
        raise ValueError("Unexpected 義項 columns")

    headwords = {
        key: han for key, _, han in heads if key and CJK_HEADWORD.fullmatch(han)
    }
    glosses = defaultdict(lambda: defaultdict(list))
    for key, sense_id, part_of_speech, gloss in senses:
        if key not in headwords:
            continue
        phrases = re.split(r"[、，]", gloss.strip().rstrip("。"))
        if not all(SHORT_GLOSS.fullmatch(phrase) for phrase in phrases):
            continue
        for phrase in dict.fromkeys(phrases):
            glosses[phrase][headwords[key]].append({
                "headword_id": key,
                "sense_id": sense_id,
                "part_of_speech": part_of_speech,
                "gloss": gloss,
            })
    return glosses


def write_identical_or_new(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing output differs: {path}")
        return
    with path.open("xb") as destination:
        destination.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "data/splits/development_inputs.jsonl")
    parser.add_argument("--baseline", type=Path, default=ROOT / "results/development_dictionary_hits.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "results/development_dictionary_hits_expanded.jsonl")
    args = parser.parse_args()

    direct = load_dictionary(DICTIONARY)
    glosses = load_glosses()
    keys = sorted(set(direct) | set(glosses), key=lambda key: (-len(key), key))
    matcher = re.compile("|".join(map(re.escape, keys)))
    inputs = [json.loads(line) for line in args.inputs.read_text(encoding="utf-8").splitlines()]
    baseline = [json.loads(line) for line in args.baseline.read_text(encoding="utf-8").splitlines()]
    if not inputs or any(set(row) != {"id", "source_zh"} for row in inputs):
        raise ValueError("Use a nonempty source-only input JSONL with id and source_zh")
    if len({row["id"] for row in inputs}) != len(inputs):
        raise ValueError("Duplicate input IDs")
    output = []
    for item, previous in zip(inputs, baseline, strict=True):
        if item != {key: previous[key] for key in ("id", "source_zh")}:
            raise ValueError("Baseline and source-only inputs differ")
        hits = []
        for match in matcher.finditer(normalize(item["source_zh"])):
            key = match.group()
            direct_forms = {candidate["target_nan"]: candidate["forms"] for candidate in direct.get(key, [])}
            gloss_forms = glosses.get(key, {})
            hits.append({
                "matched_zh": key,
                "start_normalized": match.start(),
                "end_normalized": match.end(),
                "candidates": [
                    {
                        "target_nan": han,
                        "direct_forms": direct_forms.get(han, []),
                        "gloss_senses": gloss_forms.get(han, []),
                    }
                    for han in sorted(direct_forms.keys() | gloss_forms.keys())
                ],
            })
        output.append({**item, "baseline_hit": bool(previous["hits"]), "hits": hits})
    result = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output)
    write_identical_or_new(args.output, result.encode("utf-8"))
    print(f"Additional keys: {len(set(glosses) - set(direct))}")
    print(f"Covered: {sum(bool(row['hits']) for row in output)}/{len(output)}")
    print(f"Newly covered: {sum(bool(row['hits']) and not row['baseline_hit'] for row in output)}")


if __name__ == "__main__":
    main()
