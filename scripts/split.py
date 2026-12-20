
import pandas as pd
from pathlib import Path


# ==================================================
# 1. 路徑設定
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_DIR = DATA_DIR / "splits"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. 實驗參數
# ==================================================

RANDOM_SEED = 42
DEV_SIZE = 100
POOL_SIZE = 1000

DEV_ALLOCATION = {
    "1-5": 1,
    "6-10": 26,
    "11-15": 59,
    "16-20": 10,
    "21-30": 3,
    "31+": 1
}

assert sum(DEV_ALLOCATION.values()) == DEV_SIZE


# ==================================================
# 3. 讀取候選語料
# ==================================================

df = pd.read_csv(
    PROCESSED_DIR / "icorpus_leakage_filtered.csv",
    encoding="utf-8-sig",
    keep_default_na=False
)

print("Total candidates:", len(df))

assert len(df) == 60881
assert df["pair_id"].is_unique


# ==================================================
# 4. 分析原文群組
# ==================================================

source_counts = df.groupby("source_match_key").size()

print("\n===== Source Group Analysis =====")
print("Total pairs:", len(df))
print("Unique source groups:", len(source_counts))
print("Groups with multiple translations:",
      (source_counts > 1).sum())
print("Largest group size:", source_counts.max())

print("\nGroup size distribution:")
print(source_counts.value_counts().sort_index())


# 查看具有多個譯文的群組

duplicate_groups = source_counts[source_counts > 1]

duplicate_samples = df[
    df["source_match_key"].isin(duplicate_groups.index)
].sort_values("source_match_key")

print("\n===== Multiple Translation Samples =====")

print(
    duplicate_samples[
        ["pair_id", "source_zh", "target_nan"]
    ].head(20).to_string(index=False)
)


# ==================================================
# 5. Development Set 候選語料篩選
# ==================================================

single_source_keys = source_counts[
    source_counts == 1
].index

dev_candidates = df[
    df["source_match_key"].isin(single_source_keys) &
    df["source_match_key"].ne("") &
    ~df["has_ids"] &
    ~df["has_asterisk"] &
    ~df["possible_romanization"] &
    ~df["is_length_outlier"]
].copy()

print("\n===== Development Candidates =====")
print("Before filtering:", len(df))
print("After filtering:", len(dev_candidates))
print("Excluded:", len(df) - len(dev_candidates))


# ==================================================
# 6. 分析句子長度
# ==================================================

print("\n===== Development Length Analysis =====")

print(dev_candidates["source_char_length"].describe())

dev_candidates["length_group"] = pd.cut(
    dev_candidates["source_char_length"],
    bins=[0, 5, 10, 15, 20, 30, float("inf")],
    labels=[
        "1-5",
        "6-10",
        "11-15",
        "16-20",
        "21-30",
        "31+"
    ]
)

print("\nLength distribution:")

print(
    dev_candidates["length_group"]
    .value_counts()
    .sort_index()
)


# ==================================================
# 7. Development Set 分層抽樣
# ==================================================

dev_samples = []

for group, n in DEV_ALLOCATION.items():

    # 取得指定長度區間的候選語料
    group_df = dev_candidates[
        dev_candidates["length_group"] == group
    ]

    # 確認候選語料數量足夠
    assert len(group_df) >= n

    # 隨機抽取指定數量
    sampled = group_df.sample(
        n=n,
        random_state=RANDOM_SEED,
        replace=False
    )

    # 儲存各層抽樣結果
    dev_samples.append(sampled)

    print(f"Group {group}: sampled {len(sampled)}")


# ==================================================
# 8. 合併與打亂抽樣結果
# ==================================================

dev_df = pd.concat(
    dev_samples,
    ignore_index=True
)

dev_df = dev_df.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)


# ==================================================
# 9. 驗證 Development Set
# ==================================================

assert len(dev_df) == DEV_SIZE
assert dev_df["pair_id"].is_unique
assert dev_df["source_match_key"].is_unique

for group, n in DEV_ALLOCATION.items():
    assert (dev_df["length_group"] == group).sum() == n

print("\n===== Development Set =====")
print("Total samples:", len(dev_df))

print("\nLength distribution:")

print(
    dev_df["length_group"]
    .value_counts()
    .sort_index()
)

print("\nLength statistics:")

print(dev_df["source_char_length"].describe())

print("\nSample sentences:")

print(
    dev_df[
        ["pair_id", "source_zh", "target_nan"]
    ].head(10).to_string(index=False)
)


# ==================================================
# 10. 輸出 Development Set 品質校驗表
# ==================================================

dev_review = dev_df[
    [
        "pair_id",
        "source_zh",
        "target_nan",
        "source_char_length",
        "length_group"
    ]
].copy()

dev_review["review_decision"] = ""
dev_review["review_note"] = ""

dev_review.to_csv(
    SPLIT_DIR / "dev_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== Output =====")
print("Development review file:")
print(SPLIT_DIR / "dev_review.csv")


# ==================================================
# 11. 自動讀取多輪品質校驗結果
# ==================================================

review_files = [SPLIT_DIR / "dev_reviewed.csv"]

review_rounds = {}

for path in SPLIT_DIR.glob(
    "dev_replacement_round*_reviewed.csv"
):
    round_number = int(
        path.stem.split("round")[1].split("_")[0]
    )
    review_rounds[round_number] = path

latest_round = max(review_rounds, default=1)

assert set(review_rounds) == set(
    range(2, latest_round + 1)
)

review_files.extend(
    review_rounds[r]
    for r in sorted(review_rounds)
)

reviewed_list = []

print("\n===== Review Files =====")

for path in review_files:

    review = pd.read_csv(
        path,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    assert review["pair_id"].is_unique

    assert review["review_decision"].isin(
        ["keep", "remove", "uncertain"]
    ).all()

    # 確認校驗檔與原始抽樣表一致
    if path.name == "dev_reviewed.csv":
        template = dev_df
    else:
        template = pd.read_csv(
            path.with_name(
                path.name.replace("_reviewed", "")
            ),
            encoding="utf-8-sig",
            keep_default_na=False
        )

    check_cols = [
        "pair_id", "source_zh", "target_nan",
        "source_char_length", "length_group"
    ]

    pd.testing.assert_frame_equal(
        review[check_cols]
        .sort_values("pair_id")
        .reset_index(drop=True),
        template[check_cols]
        .sort_values("pair_id")
        .reset_index(drop=True),
        check_dtype=False,
        check_categorical=False
    )

    review["review_file"] = path.name

    reviewed_list.append(review)

    print(f"{path.name}: {len(review)} samples")


# ==================================================
# 12. 合併所有品質校驗結果
# ==================================================

all_reviewed_df = pd.concat(
    reviewed_list,
    ignore_index=True
)

assert all_reviewed_df["pair_id"].is_unique

assert all_reviewed_df["pair_id"].isin(
    dev_candidates["pair_id"]
).all()

reviewed_ids = set(
    all_reviewed_df["pair_id"]
)

kept_df = all_reviewed_df[
    all_reviewed_df["review_decision"] == "keep"
].copy()

assert len(kept_df) <= DEV_SIZE

print("\n===== Cumulative Review Results =====")

print(
    all_reviewed_df["review_decision"].value_counts()
)

print("Total reviewed:", len(all_reviewed_df))
print("Total kept:", len(kept_df))
print("Required replacements:", DEV_SIZE - len(kept_df))

all_reviewed_df.to_csv(
    SPLIT_DIR / "dev_review_log.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 13. 計算各長度區間缺額
# ==================================================

replacement_allocation = {}

print("\n===== Replacement Allocation =====")

for group, target_n in DEV_ALLOCATION.items():

    current_n = (
        kept_df["length_group"] == group
    ).sum()

    missing_n = target_n - current_n

    assert missing_n >= 0

    replacement_allocation[group] = missing_n

    print(
        f"Group {group}: "
        f"target={target_n}, "
        f"kept={current_n}, "
        f"missing={missing_n}"
    )

total_missing = sum(
    replacement_allocation.values()
)

assert total_missing == DEV_SIZE - len(kept_df)


# ==================================================
# 14. 判斷是否完成 Development Set
# ==================================================

if total_missing == 0:

    # 從原始候選資料取回完整欄位
    final_dev_df = dev_candidates[
        dev_candidates["pair_id"].isin(
            kept_df["pair_id"]
        )
    ].copy()

    final_dev_df = final_dev_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    assert len(final_dev_df) == DEV_SIZE
    assert final_dev_df["pair_id"].is_unique
    assert final_dev_df["source_match_key"].is_unique

    for group, n in DEV_ALLOCATION.items():
        assert (
            final_dev_df["length_group"] == group
        ).sum() == n

    final_dev_df.to_csv(
        SPLIT_DIR / "dev_final.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== Development Set Completed =====")
    print("Total samples:", len(final_dev_df))
    print(SPLIT_DIR / "dev_final.csv")


# ==================================================
# 15. 尚未完成：自動進行下一輪替補
# ==================================================

else:

    next_round = latest_round + 1

    replacement_seed = (
        RANDOM_SEED + next_round - 1
    )

    output_path = (
        SPLIT_DIR /
        f"dev_replacement_round{next_round}.csv"
    )

    print(f"\n===== Replacement Round {next_round} =====")
    print("Random seed:", replacement_seed)

    if output_path.exists():

        print("Replacement file already exists.")
        print("Please finish reviewing this file first:")
        print(output_path)

    else:

        replacement_candidates = dev_candidates[
            ~dev_candidates["pair_id"].isin(
                reviewed_ids
            )
        ].copy()

        replacement_samples = []

        for group, n in replacement_allocation.items():

            if n == 0:
                continue

            group_df = replacement_candidates[
                replacement_candidates["length_group"]
                == group
            ]

            assert len(group_df) >= n, (
                f"Not enough candidates in group {group}"
            )

            sampled = group_df.sample(
                n=n,
                random_state=replacement_seed,
                replace=False
            )

            replacement_samples.append(sampled)

            print(f"Group {group}: sampled {len(sampled)}")

        replacement_df = pd.concat(
            replacement_samples,
            ignore_index=True
        )

        assert len(replacement_df) == total_missing
        assert replacement_df["pair_id"].is_unique

        assert not replacement_df["pair_id"].isin(
            reviewed_ids
        ).any()

        replacement_review = replacement_df[
            [
                "pair_id",
                "source_zh",
                "target_nan",
                "source_char_length",
                "length_group"
            ]
        ].copy()

        replacement_review["review_decision"] = ""
        replacement_review["review_note"] = ""

        replacement_review.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        print("\n===== Replacement Output =====")
        print("Total replacements:", len(replacement_review))
        print(output_path)
