# V3 Development C1–C4

在解壓縮目錄使用原 hokkien 環境。沿用 A 組 Qwen3-8B checkpoint、Original Prompt、BF16、greedy、thinking 關閉、256 tokens、k=4。需要 numpy、torch、transformers。首次使用 BAAI/bge-small-zh-v1.5 會下載至 Hugging Face 快取。離線執行請每次都加 --encoder 本機模型路徑。

```bash
python -B run_v3_c.py --dry-run
python -B run_v3_c.py --model ../models/Qwen3-8B --smoke
python -B run_v3_c.py --model ../models/Qwen3-8B
wc -l v3_dev_c1_c4.jsonl
```

第一步用 CPU 編碼及建立 400 組 prompt。第二步產生 4 筆。第三步續跑至 400 筆。每次啟動都重算檢索，使用相同環境與路徑續跑。回傳 v3_dev_c1_c4.jsonl。

只使用華語原文檢索。BGE 使用原句、CLS、L2 正規化。每組 retrieval_scores 記錄以下選例分數，各組尺度不同。

- C1 取 cosine 前四名。
- C2 對 C1 與正分 BM25 排名做等權 RRF，排名從 1 起算，常數 60。
- C3 每次選擇新增最多 IDF 加權相異字元 bigram 的範例。同分依 BM25、cosine、ID 排序。增益為零時同樣處理。
- C4 全池 greedy MMR，0.7 倍查詢 cosine 減去 0.3 倍與已選範例的最大 cosine。第一筆按查詢相似度。
- 最終同分按 ID 升冪。空白及截斷保留原始輸出，評分欄為空。
