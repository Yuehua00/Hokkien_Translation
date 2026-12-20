import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import unicodedata

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw" / "icorpus_ka1_han3-ji7-master"
# print(ROOT_DIR)
# print(DATA_DIR)

zh_file = next(DATA_DIR.rglob("原始華語.txt"))
zh_texts = zh_file.read_text(encoding="utf-8").splitlines()

nan_file = next(DATA_DIR.rglob("自動標人工改漢字.txt"))
nan_texts = nan_file.read_text(encoding="utf-8").splitlines()

print("華語筆數：", len(zh_texts))
print("台語筆數：", len(nan_texts))
assert len(zh_texts) == len(nan_texts), "資料筆數不一致"
print("資料筆數一致！")

df = pd.DataFrame({
    "source_zh": zh_texts,
    "target_nan": nan_texts
})
print("\n===== Basic Information =====")
print(df.shape)
print(df.head())

print("\n===== Missing Values =====")
print(df.isna().sum())

print("\n===== Empty Strings =====")
print(df["source_zh"].str.strip().eq("").sum())
print(df["target_nan"].str.strip().eq("").sum())

print("\n===== Duplicates =====")
print("Duplicate pairs:", df.duplicated().sum())
print("Duplicate source:", df["source_zh"].duplicated().sum())
print("Duplicate target:", df["target_nan"].duplicated().sum())

# print("\n===== Length Statistics =====")
# df["source_length"] = df["source_zh"].str.len()
# df["target_length"] = df["target_nan"].str.len()
# print(df[["source_length", "target_length"]].describe())
# plt.hist(df["source_length"], bins=50)
# plt.title("Source Text Length Distribution")
# plt.xlabel("Character Length")
# plt.ylabel("Frequency")
# plt.show()

unique_df = df.drop_duplicates()
print("Unique pairs", len(unique_df))
print("Duplicate source: ", unique_df["source_zh"].duplicated().sum())
print("Duplicate target: ", unique_df["target_nan"].duplicated().sum())

duplicate_source = unique_df[unique_df["source_zh"].duplicated(keep=False)]
duplicate_source = duplicate_source.sort_values("source_zh")
print(duplicate_source.head(10).to_string(index=False))

df["source_length"] = df["source_zh"].str.len()
df["target_length"] = df["target_nan"].str.len()
print("\n===== Length Statistics =====")
print(df[["source_length", "target_length"]].describe())
df["target_length_no_space"] = (df["target_nan"].str.replace(r"\s+", "", regex=True).str.len())
print(df["target_length_no_space"].describe())


# Text Normalization : 有多少重複資料只是因為空格或文字格式不同？
def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    text = " ".join(text.split())
    return text

df["source_normalized"] = df["source_zh"].apply(normalize_text)
df["target_normalized"] = df["target_nan"].apply(normalize_text)

print("\n===== Normalized Duplicate Analysis =====")
print("Original duplicates:", df.duplicated(subset=["source_zh", "target_nan"]).sum())
print("Normanlized duplicates:", df.duplicated(subset=["source_normalized", "target_normalized"]).sum())

df["source_no_space"] = (df["source_normalized"].str.replace(r"\s+", "", regex=True))
df["target_no_space"] = (df["target_normalized"].str.replace(r"\s+", "", regex=True))
print("\n===== Whitespace Analysis =====")
print("No-space duplicates:", df.duplicated(subset=["source_no_space", "target_no_space"]).sum())

# 確認因為斷詞方式不一樣的資料
unique_df = df.drop_duplicates(subset=["source_zh", "target_nan"])
space_duplicates = unique_df[unique_df.duplicated(subset=["source_no_space", "target_no_space"], keep=False)]
space_duplicates = space_duplicates.sort_values(["source_no_space", "target_no_space"])
print(space_duplicates[["source_zh", "target_nan"]].head(20).to_string(index=False))

print("\n===== Script Analysis =====")
latin_mask = df["target_nan"].str.contains(r"[A-Za-z]", regex=True)
print("COntains Latin letters:", latin_mask.sum())
print("Percentage:", latin_mask.mean() * 100)

latin_df = df[latin_mask]
print(latin_df[["source_zh", "target_nan"]].sample(n=20, random_state=42).to_string(index=False))

# 統計字聲調拼音
print("\n===== Romanization Analysis =====")
tone_mask = df["target_nan"].str.contains(r"[A-Za-z]+[1-9]", regex=True)
print("Possible romainization:", tone_mask.sum())
print("Percentage:", tone_mask.mean() * 100)
tone_df = df[tone_mask]
print(tone_df[["source_zh", "target_nan"]].sample(n=min(20, len(tone_df)), random_state=42).to_string(index=False))

df["has_latin"] = latin_mask
df["possible_romanization"] = tone_mask

# 計算長度比例
df["source_char_length"] = df["source_no_space"].str.len()
df["target_char_length"] = df["target_no_space"].str.len()
df["length_ratio"] = (df["target_char_length"] / df["source_char_length"])
print("\n===== Length Ratio Analysis =====")
print(df["length_ratio"].describe())
columns = ["source_zh", "target_nan", "length_ratio"]
print("\n===== Lowest Length Ratio =====")
print(df.nsmallest(10, "length_ratio")[columns].to_string(index=False))
print("\n===== Highest Length Ratio =====")
print(df.nlargest(10, "length_ratio")[columns].to_string(index=False))

# 統計異常長度的資料量
print("\n===== Length Ratio Outliers =====")
for threshold in [0.7, 0.8, 0.9]:
    count = (df["length_ratio"] < threshold).sum()
    print(f"Ratio < {threshold}: {count}")

for threshold in [1.2, 1.5, 2.0]:
    count = (df["length_ratio"] > threshold).sum()
    print(f"Ratio > {threshold}: {count}")

# 檢查異常符號
print("\n===== Abnormal Character Analysis =====")
symbol_mask = df["target_nan"].str.contains(r"[＊*⿰-⿿]",regex=True)
print("Possible abnormal characters:", symbol_mask.sum())
print(df[symbol_mask][["source_zh", "target_nan"]].head(20).to_string(index=False))

# 翻譯品質隨機抽樣
print("\n===== Random Quality Inspection =====")
print(unique_df[["source_zh", "target_nan"]].sample(n=30, random_state=42).to_string(index=False))

# 人工檢查門檻
length_outlier_mask = ((df["length_ratio"] < 0.7) | (df["length_ratio"] > 2.0))

# 特殊字元分析
asterisk_mask = df["target_nan"].str.contains(r"[＊*]", regex=True)
ids_mask = df["target_nan"].str.contains(r"[⿰-⿿]", regex=True)
print("Asterisk:", asterisk_mask.sum())
print("IDS:", ids_mask.sum())

