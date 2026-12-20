"""Compare exact matches with gloss-only matches constrained by source boundaries."""

import json
import re

from dictionary_lookup import ROOT, normalize
from dictionary_lookup_expanded import load_glosses, load_dictionary, DICTIONARY, write_identical_or_new


def source_boundaries(source):
    boundaries = {0}
    offset = 0
    for part in re.findall(r"[^\s\W]+|[^\w\s]", source):
        offset += len(normalize(part))
        boundaries.add(offset)
    if offset != len(normalize(source)):
        # Rare characters outside the regex's word class must still count in offsets.
        boundaries = {0}
        offset = 0
        for part in source.split():
            offset += len(normalize(part))
            boundaries.add(offset)
    return boundaries


def main():
    direct = load_dictionary(DICTIONARY)
    glosses = load_glosses()
    inputs = ROOT / "data/splits/development_inputs.jsonl"
    before = ROOT / "results/development_dictionary_hits_expanded.jsonl"
    target = ROOT / "results/development_dictionary_hits_boundary.jsonl"
    keys = sorted(set(direct) | set(glosses), key=lambda key: (-len(key), key))
    alternatives = re.compile("|".join(map(re.escape, keys)))
    rows = []
    with inputs.open(encoding="utf-8") as source, before.open(encoding="utf-8") as previous:
        for line, previous_line in zip(source, previous, strict=True):
            item = json.loads(line)
            expanded = json.loads(previous_line)
            if item != {key: expanded[key] for key in ("id", "source_zh")}:
                raise ValueError("Expanded matches do not align with the development inputs")
            text = normalize(item["source_zh"])
            boundaries = source_boundaries(item["source_zh"])
            # Constrain gloss keys before selecting spans so a rejected long match
            # cannot mask a shorter qualifying match at the same position.
            allowed = {}
            for start in range(len(text)):
                match = alternatives.match(text, start)
                if not match:
                    continue
                for end in range(match.end(), start + 1, -1):
                    key = text[start:end]
                    on_boundary = start in boundaries and end in boundaries
                    if key in direct or (on_boundary and key in glosses):
                        allowed[start] = (end, key, on_boundary)
                        break
            hits = []
            next_start = 0
            for start, (end, key, on_boundary) in allowed.items():
                if start < next_start:
                    continue
                forms = {candidate["target_nan"]: candidate["forms"] for candidate in direct.get(key, [])}
                senses = glosses.get(key, {}) if on_boundary else {}
                hits.append({
                    "matched_zh": key,
                    "start_normalized": start,
                    "end_normalized": end,
                    "candidates": [
                        {"target_nan": han, "direct_forms": forms.get(han, []), "gloss_senses": senses.get(han, [])}
                        for han in sorted(forms.keys() | senses.keys())
                    ],
                })
                next_start = end
            rows.append({**item, "baseline_hit": expanded["baseline_hit"], "hits": hits})
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    write_identical_or_new(target, payload.encode("utf-8"))
    print(f"Covered after boundary filter: {sum(bool(row['hits']) for row in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
