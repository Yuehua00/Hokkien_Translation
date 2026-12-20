# V3 D1–D3

在解壓縮目錄使用 A 組 hokkien 環境及同一份 Qwen3-8B。檢索使用 Python 標準函式庫。推論使用 torch、transformers 和支援 BF16 的 CUDA GPU。

```bash
python -B run_v3_d.py --dry-run
python -B run_v3_d.py --model ../models/Qwen3-8B --smoke
python -B run_v3_d.py --model ../models/Qwen3-8B
wc -l v3_dev_d1_d3.jsonl
```

Smoke 產生 3 筆，正式執行接續至 300 筆。請用同一路徑和環境續跑。回傳 v3_dev_d1_d3.jsonl。截斷和空白保留原始輸出，評分用空字串。

## 方法

沿用 A 組 Original Prompt、BF16、greedy、thinking 關閉、256 tokens、k=4、seed=42。檢索同分按原 BM25 再按 ID，D1 同分直接按 ID。字元 bigram 使用 NFC 並去空白和標點。僅用 Example Pool 的 1,000 對華台文本建立索引和權重。查詢只用 Dev 華語。

N 是華語含該 bigram 的範例筆數，M 是其中台語缺少該 bigram 的筆數。p=(M+1)/(N+2)，採 Beta(1,1) 平滑。這是字面變化的近似值，可能受語序、用字或重複出現影響。每筆範例也參與估計自己的詞項權重。

- D1 將 BM25 的 IDF 乘以 p，k1=1.5，b=0.75。
- D2 每步選新增相異 bigram 的 IDF × p 總和最高者，涵蓋飽和時依原 BM25 排序。
- D3 取原 BM25 前 20 名。原分數加上該範例華語有、台語缺少的查詢 bigram 的 D1 分數貢獻，再取前四名。
- retrieval_scores 為各組選例分數，bm25_scores 為同一順序的原始 BM25 分數。
