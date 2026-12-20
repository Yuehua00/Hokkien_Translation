
import pandas as pd
import unicodedata
from pathlib import Path
from rapidfuzz import fuzz, process


# ==================================================
# 01. Configuration
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = DATA_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FUZZY_THRESHOLD = 80
MIN_FUZZY_LENGTH = 6


# ==================================================
# 02. Load Dataset
# ==================================================

pool_df = pd.read_csv(
    OUTPUT_DIR / "icorpus_eligible.csv",
    encoding="utf-8-sig",
    keep_default_na=False
)

test_df = pd.read_parquet(
    DATA_DIR / "raw" / "icorpus-100" / "test.parquet"
)

test_df = test_df.rename(columns={
    "ID": "test_id",
    "ZH": "source_zh",
    "HAN": "target_nan"
})

assert len(pool_df) == 61354
assert len(test_df) == 100
assert pool_df["pair_id"].is_unique
assert test_df["test_id"].is_unique
assert not test_df[["source_zh", "target_nan"]].isna().any().any()

print("\n===== Load Dataset =====")
print("Candidate dataset:", pool_df.shape)
print("Test dataset:", test_df.shape)


# ==================================================
# 03. Text Normalization
# ==================================================

# 3.1 NFC 正規化與移除空白
def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    return "".join(text.split())


# 3.2 NFC 正規化、移除空白與標點符號
def normalize_for_matching(text):
    text = unicodedata.normalize("NFC", text)

    return "".join(
        char for char in text
        if not char.isspace()
        and not unicodedata.category(char).startswith("P")
    )


# 3.3 建立測試集比對欄位
test_df["source_no_space"] = test_df["source_zh"].apply(
    normalize_text
)

test_df["target_no_space"] = test_df["target_nan"].apply(
    normalize_text
)


# 3.4 建立移除標點後的比對欄位
pool_df["source_match_key"] = pool_df["source_zh"].apply(
    normalize_for_matching
)

test_df["source_match_key"] = test_df["source_zh"].apply(
    normalize_for_matching
)


# 3.5 建立測試集比對集合
test_sources = set(test_df["source_no_space"])
test_targets = set(test_df["target_no_space"])
test_match_keys = set(test_df["source_match_key"])

assert "" not in test_sources
assert "" not in test_targets

test_match_keys.discard("")

print("\n===== Text Normalization =====")
print("Unique test sources:", len(test_sources))
print("Unique test targets:", len(test_targets))


# ==================================================
# 04. Exact Matching
# ==================================================

# 4.1 華語原文比對
pool_df["exact_source_match"] = pool_df[
    "source_no_space"
].isin(test_sources)


# 4.2 台語譯文比對
pool_df["exact_target_match"] = pool_df[
    "target_no_space"
].isin(test_targets)


# 4.3 華語與台語分別命中
pool_df["exact_both_match"] = (
    pool_df["exact_source_match"] &
    pool_df["exact_target_match"]
)


# 4.4 完整翻譯配對比對
test_pairs = set(zip(
    test_df["source_no_space"],
    test_df["target_no_space"]
))

pool_df["exact_pair_match"] = [
    (source, target) in test_pairs
    for source, target in zip(
        pool_df["source_no_space"],
        pool_df["target_no_space"]
    )
]

print("\n===== Exact Matching =====")
print("Source matches:", pool_df["exact_source_match"].sum())
print("Target matches:", pool_df["exact_target_match"].sum())
print("Both matches:", pool_df["exact_both_match"].sum())
print("Pair matches:", pool_df["exact_pair_match"].sum())


# ==================================================
# 05. Substring Matching
# ==================================================

# 5.1 雙向子字串比對函式
def check_substring(text, test_texts):

    if not text:
        return False

    for test_text in test_texts:

        if not test_text:
            continue

        if text in test_text or test_text in text:
            return True

    return False


# 5.2 執行子字串比對
pool_df["substring_match"] = pool_df[
    "source_no_space"
].apply(
    lambda text: check_substring(text, test_sources)
)


# 5.3 取得新增命中資料
substring_only = pool_df[
    pool_df["substring_match"] &
    ~pool_df["exact_source_match"]
].copy()

print("\n===== Substring Matching =====")
print("Total matches:", pool_df["substring_match"].sum())
print("Additional matches:", len(substring_only))


# 5.4 分析命中資料長度
print("\n===== Substring Length Analysis =====")
print(substring_only["source_char_length"].describe())


# 5.5 尋找對應測試題 ID
def find_matched_test_ids(text):

    matched_ids = []

    for _, row in test_df.iterrows():

        test_text = row["source_no_space"]

        if text and test_text:
            if text in test_text or test_text in text:
                matched_ids.append(row["test_id"])

    return matched_ids


substring_only["matched_test_ids"] = substring_only[
    "source_no_space"
].apply(find_matched_test_ids)

substring_only["matched_test_count"] = substring_only[
    "matched_test_ids"
].apply(len)


# ==================================================
# 06. Normalized Substring Matching
# ==================================================

pool_df["normalized_substring_match"] = pool_df[
    "source_match_key"
].apply(
    lambda text: check_substring(text, test_match_keys)
)

normalized_only = pool_df[
    pool_df["normalized_substring_match"] &
    ~pool_df["substring_match"]
].copy()

print("\n===== Normalized Substring Matching =====")
print(
    "Total matches:",
    pool_df["normalized_substring_match"].sum()
)
print("Additional matches:", len(normalized_only))


# ==================================================
# 07. Fuzzy Matching
# ==================================================

# 7.1 篩選尚未命中的候選語料
remaining_df = pool_df[
    ~pool_df["substring_match"] &
    ~pool_df["normalized_substring_match"] &
    (pool_df["source_match_key"].str.len() >= MIN_FUZZY_LENGTH)
].copy()

print("\n===== Fuzzy Matching =====")
print("Candidates for fuzzy matching:", len(remaining_df))


# 7.2 建立測試集字典
test_choices = test_df.set_index(
    "test_id"
)["source_match_key"].to_dict()

test_choices = {
    test_id: text
    for test_id, text in test_choices.items()
    if text
}


# 7.3 尋找最相似的測試句
def find_best_match(text):

    return process.extractOne(
        text,
        test_choices,
        scorer=fuzz.partial_ratio
    )


remaining_df["fuzzy_result"] = remaining_df[
    "source_match_key"
].apply(find_best_match)


# 7.4 取得比對結果
remaining_df["fuzzy_score"] = remaining_df[
    "fuzzy_result"
].apply(lambda x: x[1])

remaining_df["fuzzy_test_id"] = remaining_df[
    "fuzzy_result"
].apply(lambda x: x[2])

remaining_df["fuzzy_test_text"] = remaining_df[
    "fuzzy_result"
].apply(lambda x: x[0])


# 7.5 統計不同相似度門檻
for threshold in [80, 85, 90, 95, 100]:

    count = (
        remaining_df["fuzzy_score"] >= threshold
    ).sum()

    print(f"Score >= {threshold}: {count}")


# 7.6 篩選達到排除門檻的資料
fuzzy_matches = remaining_df[
    remaining_df["fuzzy_score"] >= FUZZY_THRESHOLD
].copy()

fuzzy_ids = set(fuzzy_matches["pair_id"])

pool_df["fuzzy_match"] = pool_df["pair_id"].isin(
    fuzzy_ids
)

print("Fuzzy threshold:", FUZZY_THRESHOLD)
print("Fuzzy matches:", len(fuzzy_matches))


# 7.7 將相似度資訊整合回候選語料
fuzzy_columns = [
    "pair_id",
    "fuzzy_score",
    "fuzzy_test_id",
    "fuzzy_test_text"
]

pool_df = pool_df.merge(
    remaining_df[fuzzy_columns],
    on="pair_id",
    how="left",
    validate="one_to_one"
)

pool_df["fuzzy_test_id"] = pool_df[
    "fuzzy_test_id"
].astype("Int64")


# ==================================================
# 08. Leakage Removal
# ==================================================

# 8.1 整合所有重疊標記
leakage_columns = [
    "exact_source_match",
    "exact_target_match",
    "exact_pair_match",
    "substring_match",
    "normalized_substring_match",
    "fuzzy_match"
]

pool_df["potential_leakage"] = pool_df[
    leakage_columns
].any(axis=1)


# 8.2 分離重疊資料與剩餘資料
leakage_df = pool_df[
    pool_df["potential_leakage"]
].copy()

safe_df = pool_df[
    ~pool_df["potential_leakage"]
].copy()


# 8.3 統計排除結果
print("\n===== Leakage Removal =====")
print("Before:", len(pool_df))
print("Removed:", len(leakage_df))
print("Remaining:", len(safe_df))

removal_percentage = (
    len(leakage_df) / len(pool_df) * 100
)

print(f"Removal percentage: {removal_percentage:.4f}%")


# ==================================================
# 09. Data Validation
# ==================================================

assert len(leakage_df) + len(safe_df) == len(pool_df)

assert pool_df["pair_id"].is_unique
assert safe_df["pair_id"].is_unique

assert not safe_df[leakage_columns].any().any()

assert not safe_df["source_no_space"].isin(
    test_sources
).any()

assert not safe_df["target_no_space"].isin(
    test_targets
).any()

assert not safe_df["source_match_key"].isin(
    test_match_keys
).any()

assert set(leakage_df["pair_id"]).isdisjoint(
    set(safe_df["pair_id"])
)

# 確認與先導實驗既有結果一致
assert len(leakage_df) == 473
assert len(safe_df) == 60881

print("\n===== Data Validation =====")
print("All validation checks passed.")


# ==================================================
# 10. Export Dataset
# ==================================================

# 10.1 子字串比對紀錄
substring_only.to_csv(
    OUTPUT_DIR / "substring_review.csv",
    index=False,
    encoding="utf-8-sig"
)


# 10.2 正規化後新增命中紀錄
normalized_only.to_csv(
    OUTPUT_DIR / "normalized_substring_review.csv",
    index=False,
    encoding="utf-8-sig"
)


# 10.3 模糊比對命中紀錄
fuzzy_matches.drop(
    columns=["fuzzy_result"]
).to_csv(
    OUTPUT_DIR / "fuzzy_review.csv",
    index=False,
    encoding="utf-8-sig"
)


# 10.4 完整資料重疊檢查紀錄
pool_df.to_csv(
    OUTPUT_DIR / "leakage_review_log.csv",
    index=False,
    encoding="utf-8-sig"
)


# 10.5 排除的重疊候選語料
leakage_df.to_csv(
    OUTPUT_DIR / "leakage_excluded.csv",
    index=False,
    encoding="utf-8-sig"
)


# 10.6 完成重疊篩選的候選語料
safe_df.to_csv(
    OUTPUT_DIR / "icorpus_leakage_filtered.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== Export Dataset =====")
print("Review log:", len(pool_df))
print("Excluded dataset:", len(leakage_df))
print("Filtered dataset:", len(safe_df))
print("Output directory:", OUTPUT_DIR)
