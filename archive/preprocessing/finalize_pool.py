"""Merge pool reviews, list pending rows, and draw deterministic replacements."""

import argparse
from pathlib import Path

import pandas as pd


DATA = Path(__file__).resolve().parent.parent / "data"
SPLITS = DATA / "splits"
POOL_SIZE = 1000
ID = "pair_id"
TEXT = ["source_zh", "target_nan"]
FIELDS = [ID, *TEXT, "source_char_length"]
DECISION = "pool_review_decision"
NOTE = "pool_review_note"


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_rows(rows, expected, name):
    require(rows[ID].is_unique, f"{name}: duplicate IDs")
    require(rows[ID].isin(expected[ID]).all(), f"{name}: unexpected IDs")
    actual_text = rows.set_index(ID)[TEXT]
    expected_text = expected.set_index(ID).loc[rows[ID], TEXT]
    require(actual_text.equals(expected_text), f"{name}: text mismatch")


def write_new(frame, path):
    content = frame.to_csv(index=False).encode("utf-8-sig")
    if path.exists():
        require(path.read_bytes() == content, f"Existing output differs: {path}")
        return
    with path.open("xb") as output:
        output.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, default=0, help="Completed replacement rounds")
    parser.add_argument("--draw", action="store_true", help="Draw the next replacement round")
    parser.add_argument("--write", action="store_true", help="Write outputs after validation")
    args = parser.parse_args()
    require(args.round >= 0, "Round must be nonnegative")

    safe = read(DATA / "processed" / "pool_leakage_filtered.csv")
    flags = ["has_ids", "has_asterisk", "possible_romanization", "is_length_outlier"]
    quality = safe[safe["source_match_key"].ne("") & ~safe[flags].any(axis=1)]
    candidates = quality[~quality["source_match_key"].duplicated(keep=False)]
    require(len(candidates) == 59699 and candidates[ID].is_unique, "Unexpected candidate set")
    draft = read(SPLITS / "example_pool_draft.csv")
    require(len(draft) == POOL_SIZE, "Unexpected draft size")
    check_rows(draft, candidates, "Draft")
    template = read(SPLITS / "example_pool_review.csv")
    check_rows(template, draft, "Original review template")

    sources = [
        (SPLITS / "example_pool_reviewed.csv", template, 0, True),
        (SPLITS / "example_pool_extra_reviewed.csv", draft, 0, False),
    ]
    drawn = draft
    for number in range(1, args.round + 1):
        prefix = f"example_pool_replacement_round{number:02d}"
        batch = read(SPLITS / f"{prefix}.csv")
        check_rows(batch, candidates, prefix)
        require(not batch[ID].isin(drawn[ID]).any(), f"{prefix}: previously drawn IDs")
        drawn = pd.concat([drawn, candidates.set_index(ID).loc[batch[ID]].reset_index()])
        sources.append((SPLITS / f"{prefix}_reviewed.csv", batch, number, True))
    if args.write or args.draw or args.round:
        initial_batches = sorted(SPLITS.glob("example_pool_initial_batch*_reviewed.csv"))
    else:
        initial_batches = []
    sources.extend((path, draft, 0, False) for path in initial_batches)

    reviews = []
    for path, expected, number, complete in sources:
        review = read(path).rename(columns={"review_decision": DECISION, "review_note": NOTE})
        check_rows(review, expected, path.name)
        require(not complete or len(review) == len(expected), f"{path.name}: incomplete review")
        require(review[DECISION].isin(["keep", "remove", "uncertain"]).all(), f"{path.name}: invalid decision")
        require(review[NOTE].str.strip().ne("").all(), f"{path.name}: missing review note")
        reviews.append(review[[*FIELDS, DECISION, NOTE]].assign(
            review_file=path.name, replacement_round=number,
        ))

    log = pd.concat(reviews, ignore_index=True)
    require(log[ID].is_unique, "An ID occurs in multiple reviews")
    pending = drawn.loc[~drawn[ID].isin(log[ID]), FIELDS]
    kept = log.loc[log[DECISION].eq("keep"), ID]
    excluded = log[log[DECISION].isin(["remove", "uncertain"])]
    unused = candidates.loc[~candidates[ID].isin(drawn[ID])]
    print(f"Reviewed: {len(log)} {log[DECISION].value_counts().to_dict()}")
    print(f"Pending: {len(pending)}; unused candidates: {len(unused)}")

    suffix = f"_round{args.round:02d}" if args.round else ""
    if initial_batches:
        suffix += f"_batch{len(initial_batches):02d}"
    if args.write:
        write_new(log, SPLITS / f"pool_review_log{suffix}.csv")
        write_new(pending.assign(**{DECISION: "", NOTE: ""}), SPLITS / f"example_pool_pending_review{suffix}.csv")

    if args.draw:
        require(pending.empty, "Complete outstanding reviews before drawing replacements")
        deficit = POOL_SIZE - len(kept)
        require(0 < deficit <= len(unused), "No replacements needed or insufficient candidates")
        number = args.round + 1
        seed = 43 + number
        replacement = unused.sample(n=deficit, random_state=seed)[FIELDS]
        print(f"Replacement round {number}: {deficit} rows, seed={seed}")
        if args.write:
            write_new(
                replacement.assign(replacement_round=number, replacement_seed=seed, **{DECISION: "", NOTE: ""}),
                SPLITS / f"example_pool_replacement_round{number:02d}.csv",
            )

    if pending.empty and len(kept) == POOL_SIZE and args.write:
        final = drawn[drawn[ID].isin(kept)].merge(log[[ID, DECISION, NOTE]], on=ID, validate="one_to_one")
        require(len(final) == POOL_SIZE and final["source_match_key"].is_unique, "Invalid final pool")
        write_new(final, SPLITS / "example_pool_final.csv")
        write_new(excluded, SPLITS / "pool_review_excluded.csv")


if __name__ == "__main__":
    main()
