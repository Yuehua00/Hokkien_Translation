import pandas as pd
from pathlib import Path
from rapidfuzz import fuzz, process

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_DIR = DATA_DIR / "splits"

RANDOM_SEED = 42
POOL_SIZE = 1000
FUZZY_THRESHOLD = 80

df = pd.read_csv(
    PROCESSED_DIR / "icorpus_leakage_filtered.csv",
    encoding="utf-8-sig",
    keep_default_na=False
)

dev_df = pd.read_csv(
    SPLIT_DIR / "dev_final.csv",
    encoding="utf-8-sig",
    keep_default_na=False
)

review_log = pd.read_csv(
    SPLIT_DIR / "dev_review_log.csv",
    encoding="utf-8-sig",
    keep_default_na=False
)

assert len(df) == 60881
assert len(dev_df) == 100
assert len(review_log) == 128
assert dev_df["pair_id"].is_unique

print("Total candidates:", len(df))
print("Development samples:", len(dev_df))
print("Reviewed development samples:", len(review_log))


reviewed_ids = set(review_log["pair_id"])

pool_candidates = df[
    ~df["pair_id"].isin(reviewed_ids)
].copy()

print("\n===== Development ID Exclusion =====")
print("Before:", len(df))
print("Excluded:", len(df) - len(pool_candidates))
print("Remaining:", len(pool_candidates))

dev_sources = set(dev_df["source_match_key"])
dev_targets = set(dev_df["target_no_space"])

pool_candidates["exact_source_overlap"] = (
    pool_candidates["source_match_key"].isin(dev_sources)
)

pool_candidates["exact_target_overlap"] = (
    pool_candidates["target_no_space"].isin(dev_targets)
)

print("\n===== Exact Overlap =====")

print(
    "Source overlap:",
    pool_candidates["exact_source_overlap"].sum()
)

print(
    "Target overlap:",
    pool_candidates["exact_target_overlap"].sum()
)

def check_substring(text, dev_sources):

    if not text:
        return False

    for dev_text in dev_sources:

        if not dev_text:
            continue

        if text in dev_text or dev_text in text:
            return True

    return False


pool_candidates["substring_overlap"] = (
    pool_candidates["source_match_key"].apply(
        lambda text: check_substring(text, dev_sources)
    )
)

print("\n===== Substring Overlap =====")

print(
    "Substring matches:",
    pool_candidates["substring_overlap"].sum()
)

# ==================================================
# Fuzzy Matching
# ==================================================

remaining_df = pool_candidates[
    ~pool_candidates["exact_source_overlap"] &
    ~pool_candidates["exact_target_overlap"] &
    ~pool_candidates["substring_overlap"] &
    (pool_candidates["source_match_key"].str.len() >= 6)
].copy()

dev_choices = dev_df.set_index(
    "pair_id"
)["source_match_key"].to_dict()


def find_best_match(text):
    return process.extractOne(
        text,
        dev_choices,
        scorer=fuzz.partial_ratio
    )


remaining_df["fuzzy_result"] = (
    remaining_df["source_match_key"]
    .apply(find_best_match)
)

remaining_df["fuzzy_score"] = (
    remaining_df["fuzzy_result"]
    .apply(lambda x: x[1])
)

remaining_df["matched_dev_id"] = (
    remaining_df["fuzzy_result"]
    .apply(lambda x: x[2])
)

remaining_df["matched_dev_text"] = (
    remaining_df["fuzzy_result"]
    .apply(lambda x: x[0])
)

print("\n===== Fuzzy Matching =====")
print("Compared samples:", len(remaining_df))

for threshold in [80, 85, 90, 95, 100]:
    count = (
        remaining_df["fuzzy_score"] >= threshold
    ).sum()

    print(f"Score >= {threshold}: {count}")

fuzzy_matches = remaining_df[
    remaining_df["fuzzy_score"] >= FUZZY_THRESHOLD
].sort_values(
    "fuzzy_score",
    ascending=False
)

print("\n===== Fuzzy Match Samples =====")

print(
    fuzzy_matches[
        [
            "pair_id",
            "source_zh",
            "matched_dev_id",
            "matched_dev_text",
            "fuzzy_score"
        ]
    ].head(20).to_string(index=False)
)

fuzzy_ids = set(fuzzy_matches["pair_id"])

pool_candidates["fuzzy_overlap"] = (
    pool_candidates["pair_id"].isin(fuzzy_ids)
)

overlap_columns = [
    "exact_source_overlap",
    "exact_target_overlap",
    "substring_overlap",
    "fuzzy_overlap"
]

pool_candidates["potential_overlap"] = (
    pool_candidates[overlap_columns].any(axis=1)
)

excluded_df = pool_candidates[
    pool_candidates["potential_overlap"]
].copy()

safe_pool_df = pool_candidates[
    ~pool_candidates["potential_overlap"]
].copy()

assert len(excluded_df) + len(safe_pool_df) == len(pool_candidates)

assert not safe_pool_df["source_match_key"].isin(
    dev_sources
).any()

assert not safe_pool_df["pair_id"].isin(
    reviewed_ids
).any()

print("\n===== Development Overlap Removal =====")
print("Before:", len(pool_candidates))
print("Removed:", len(excluded_df))
print("Remaining:", len(safe_pool_df))

pool_candidates.to_csv(
    PROCESSED_DIR / "pool_overlap_log.csv",
    index=False,
    encoding="utf-8-sig"
)

excluded_df.to_csv(
    PROCESSED_DIR / "pool_overlap_excluded.csv",
    index=False,
    encoding="utf-8-sig"
)

safe_pool_df.to_csv(
    PROCESSED_DIR / "pool_leakage_filtered.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Example Pool Quality Filtering
# ==================================================

quality_pool_df = safe_pool_df[
    safe_pool_df["source_match_key"].ne("") &
    ~safe_pool_df["has_ids"] &
    ~safe_pool_df["has_asterisk"] &
    ~safe_pool_df["possible_romanization"] &
    ~safe_pool_df["is_length_outlier"]
].copy()

print("\n===== Quality Filtering =====")
print("Before:", len(safe_pool_df))
print("Removed:", len(safe_pool_df) - len(quality_pool_df))
print("Remaining:", len(quality_pool_df))

source_counts = quality_pool_df.groupby(
    "source_match_key"
).size()

single_source_keys = source_counts[
    source_counts == 1
].index

unique_pool_df = quality_pool_df[
    quality_pool_df["source_match_key"].isin(
        single_source_keys
    )
].copy()

print("\n===== Source Group Filtering =====")
print("Before:", len(quality_pool_df))
print("Removed:", len(quality_pool_df) - len(unique_pool_df))
print("Remaining:", len(unique_pool_df))

assert unique_pool_df["source_match_key"].is_unique

# ==================================================
# Random Sampling
# ==================================================

assert len(unique_pool_df) >= POOL_SIZE

example_pool_df = unique_pool_df.sample(
    n=POOL_SIZE,
    random_state=RANDOM_SEED,
    replace=False
).reset_index(drop=True)

assert len(example_pool_df) == POOL_SIZE
assert example_pool_df["pair_id"].is_unique
assert example_pool_df["source_match_key"].is_unique

print("\n===== Example Pool Sampling =====")
print("Total samples:", len(example_pool_df))

print("\n===== Length Statistics =====")
print(example_pool_df["source_char_length"].describe())

print("\n===== Sample Preview =====")

print(
    example_pool_df[
        ["pair_id", "source_zh", "target_nan"]
    ].head(10).to_string(index=False)
)

example_pool_df.to_csv(
    SPLIT_DIR / "example_pool_draft.csv",
    index=False,
    encoding="utf-8-sig"
)

POOL_REVIEW_SIZE = 100
POOL_REVIEW_SEED = 43

pool_review_df = example_pool_df.sample(
    n=POOL_REVIEW_SIZE,
    random_state=POOL_REVIEW_SEED,
    replace=False
)[
    [
        "pair_id",
        "source_zh",
        "target_nan",
        "source_char_length"
    ]
].copy()

pool_review_df["review_decision"] = ""
pool_review_df["review_note"] = ""

pool_review_df.to_csv(
    SPLIT_DIR / "example_pool_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== Quality Review Sampling =====")
print("Review samples:", len(pool_review_df))

