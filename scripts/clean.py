
import pandas as pd
import unicodedata
from pathlib import Path


# ==================================================
# 01. Load Data
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw" / "icorpus_ka1_han3-ji7-master"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

zh_file = next(DATA_DIR.rglob("原始華語.txt"))
nan_file = next(DATA_DIR.rglob("自動標人工改漢字.txt"))

zh_texts = zh_file.read_text(encoding="utf-8").splitlines()
nan_texts = nan_file.read_text(encoding="utf-8").splitlines()

assert len(zh_texts) == len(nan_texts), "資料筆數不一致"

df = pd.DataFrame({
    "source_zh": zh_texts,
    "target_nan": nan_texts
})

# 建立原始資料識別碼
df.insert(0, "pair_id", range(1, len(df) + 1))

print("\n===== Load Data =====")
print("Original dataset:", len(df))


# ==================================================
# 02. Data Cleaning
# ==================================================

# 2.1 移除缺失值與空字串
before = len(df)

df = df.dropna(subset=["source_zh", "target_nan"])

df = df[
    (df["source_zh"].str.strip() != "") &
    (df["target_nan"].str.strip() != "")
].copy()

print("\n===== Remove Missing Values =====")
print("Removed:", before - len(df))
print("Remaining:", len(df))


# 2.2 Unicode Normalization
def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    text = " ".join(text.split())
    return text


df["source_normalized"] = df["source_zh"].apply(normalize_text)
df["target_normalized"] = df["target_nan"].apply(normalize_text)


# 2.3 建立去重比對欄位
df["source_no_space"] = df["source_normalized"].str.replace(
    r"\s+", "", regex=True
)

df["target_no_space"] = df["target_normalized"].str.replace(
    r"\s+", "", regex=True
)


# 2.4 移除重複配對
before = len(df)

df = df.drop_duplicates(
    subset=["source_no_space", "target_no_space"],
    keep="first"
).copy()

print("\n===== Remove Duplicates =====")
print("Removed:", before - len(df))
print("Remaining:", len(df))

assert df["pair_id"].is_unique


# ==================================================
# 03. Quality Flags
# ==================================================

# 3.1 文字系統標記
df["has_latin"] = df["target_nan"].str.contains(
    r"[A-Za-z]", regex=True
)

df["possible_romanization"] = df["target_nan"].str.contains(
    r"[A-Za-z]+[1-9]", regex=True
)


# 3.2 特殊字元標記
df["has_asterisk"] = df["target_nan"].str.contains(
    r"[＊*]", regex=True
)

df["has_ids"] = df["target_nan"].str.contains(
    r"[⿰-⿿]", regex=True
)


# 3.3 長度比例標記
df["source_char_length"] = df["source_no_space"].str.len()
df["target_char_length"] = df["target_no_space"].str.len()

df["length_ratio"] = (
    df["target_char_length"] / df["source_char_length"]
)

df["is_length_outlier"] = (
    (df["length_ratio"] < 0.7) |
    (df["length_ratio"] > 2.0)
)


# 3.4 統計品質標記
flag_columns = [
    "has_latin",
    "possible_romanization",
    "has_asterisk",
    "has_ids",
    "is_length_outlier"
]

print("\n===== Quality Flags =====")
print(df[flag_columns].sum())

df["needs_review"] = df[flag_columns].any(axis=1)

print("\n===== Review Candidates =====")
print("Needs review:", df["needs_review"].sum())
print("Total pairs:", len(df))
print("Review percentage:", df["needs_review"].mean() * 100)


# ==================================================
# 04. Review Preparation
# ==================================================

# 4.1 建立檢查優先級
df["review_priority"] = "none"

df.loc[
    df["has_latin"],
    "review_priority"
] = "low"

df.loc[
    df["has_ids"] | df["possible_romanization"],
    "review_priority"
] = "medium"

df.loc[
    df["has_asterisk"] | df["is_length_outlier"],
    "review_priority"
] = "high"

print("\n===== Review Priority =====")
print(df["review_priority"].value_counts())


# 4.2 定義校驗表欄位
review_columns = [
    "pair_id",
    "source_zh",
    "target_nan",
    "length_ratio",
    "has_latin",
    "possible_romanization",
    "has_asterisk",
    "has_ids",
    "is_length_outlier",
    "review_priority",
    "review_decision",
    "review_note"
]


# 4.3 High Priority：全數檢查
high_priority_df = df[
    df["review_priority"] == "high"
].copy()

high_priority_df["review_decision"] = ""
high_priority_df["review_note"] = ""

high_priority_df[review_columns].to_csv(
    OUTPUT_DIR / "high_priority_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nHigh priority samples:", len(high_priority_df))


# 4.4 Medium Priority：隨機抽樣
medium_df = df[
    df["review_priority"] == "medium"
].copy()

medium_sample = medium_df.sample(
    n=100,
    random_state=42
).copy()

medium_sample["review_decision"] = ""
medium_sample["review_note"] = ""

medium_sample[review_columns].to_csv(
    OUTPUT_DIR / "medium_priority_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== Medium Priority Sampling =====")
print("Total medium pairs:", len(medium_df))
print("Sampled pairs:", len(medium_sample))


# ==================================================
# 05. Quality Review Integration
# ==================================================

# 5.1 讀取校驗結果
high_review = pd.read_csv(
    OUTPUT_DIR / "high_priority_reviewed.csv",
    encoding="utf-8-sig"
)

medium_review = pd.read_csv(
    OUTPUT_DIR / "medium_priority_reviewed.csv",
    encoding="utf-8-sig"
)


# 5.2 合併兩輪校驗結果
review_df = pd.concat(
    [high_review, medium_review],
    axis=0,
    ignore_index=True
)

print("\n===== Combined Review =====")
print("Reviewed pairs:", len(review_df))
print(review_df["review_decision"].value_counts())


# 5.3 驗證校驗資料完整性
assert len(review_df) == 178
assert review_df["pair_id"].is_unique
assert review_df["pair_id"].isin(df["pair_id"]).all()

assert review_df["review_decision"].isin(
    ["keep", "remove", "uncertain"]
).all()

assert set(high_review["pair_id"]) == set(high_priority_df["pair_id"])
assert set(medium_review["pair_id"]) == set(medium_sample["pair_id"])


# 5.4 選取需要合併的欄位
review_df = review_df[
    ["pair_id", "review_decision", "review_note"]
].copy()


# 5.5 整合回原始 DataFrame
before = len(df)

df = df.merge(
    review_df,
    on="pair_id",
    how="left",
    validate="one_to_one"
)

df["review_decision"] = df["review_decision"].fillna(
    "not_reviewed"
)

df["review_note"] = df["review_note"].fillna("")

assert len(df) == before

print("\n===== Review Results =====")
print(df["review_decision"].value_counts())
print("Total pairs:", len(df))


# ==================================================
# 06. Data Eligibility
# ==================================================

df["is_valid"] = df["review_decision"] != "remove"

df["is_eligible"] = ~df["review_decision"].isin(
    ["remove", "uncertain"]
)

cleaned_df = df[df["is_valid"]].copy()
eligible_df = df[df["is_eligible"]].copy()

print("\n===== Data Eligibility =====")
print("Total pairs:", len(df))
print("Valid pairs:", len(cleaned_df))
print("Eligible pairs:", len(eligible_df))
print("Removed pairs:", (~df["is_valid"]).sum())
print("Excluded pairs:", (~df["is_eligible"]).sum())


# ==================================================
# 07. Export Dataset
# ==================================================

df.to_csv(
    OUTPUT_DIR / "icorpus_review_log.csv",
    index=False,
    encoding="utf-8-sig"
)

cleaned_df.to_csv(
    OUTPUT_DIR / "icorpus_cleaned.csv",
    index=False,
    encoding="utf-8-sig"
)

eligible_df.to_csv(
    OUTPUT_DIR / "icorpus_eligible.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== Export Dataset =====")
print("Review log:", len(df))
print("Cleaned dataset:", len(cleaned_df))
print("Eligible dataset:", len(eligible_df))
print("Output directory:", OUTPUT_DIR)
