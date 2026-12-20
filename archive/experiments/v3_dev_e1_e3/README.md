# V3 E1–E3

使用原 hokkien 環境，從解壓縮目錄執行。推論沿用 Original Prompt、BF16、greedy、關閉 thinking、最多 256 個新 token。需 CUDA BF16、torch、transformers。檢索只使用 Python 標準函式庫。

```bash
python -B run_v3_e.py --dry-run
opts=(--model ../models/Qwen3-8B --reuse ../v3_dev_a0_a2/v3_dev_a0_a2.jsonl ../v3_dev_d1_d3/v3_dev_d1_d3.jsonl)
python -B run_v3_e.py "${opts[@]}" --smoke
python -B run_v3_e.py "${opts[@]}"
wc -l v3_dev_e1_e3.jsonl
```

smoke 先處理第一句的 13 個條件，正式執行會續跑至 1300 列。若舊檔位於其他目錄請調整路徑。若無舊檔可省略 --reuse 及其參數，預設仍略過 A2/D1 兩個完整條件。重用只在檢索完成後依同一 ID、華語原文、完整 messages 比對，核對模型路徑、檔案資訊、套件版本、選項及資料雜湊。重用的列記錄 reused_from，耗時為 null。重跑請沿用同一環境與參數。

## 實驗

只使用 1000 筆 Pool 估計權重。字元 bigram 去空白標點且 NFC 正規化。N 為 Pool 華語含詞項的文件數，M 為這些文件中台語未保留該字串的筆數。p=(M+1)/(N+2)。BM25 k1=1.5、b=0.75，同分按 ID。檢索分數僅在各條件內比較。

- E1a/b/c 使用 IDF × (1−α+αp)，α 分別為 0.25、0.5、0.75，k=4。端點沿用 A2、D1。
- E2_bm25_k 與 E2_ta_k 各測 k=1、2、8、16。k=4 沿用 A2、D1。固定範例數而非 token 預算。
- E3_shuffle 在 N 完全相同的詞項內打亂 p，seed 42，單一排列。E3_frequency 使用 IDF²，僅依華語文件頻率加權。兩組 k=4。
- 回傳 v3_dev_e1_e3.jsonl。空白或截斷列保留原始輸出，評分欄為空。

## 換模型

使用相容 Transformers AutoModelForCausalLM、system 訊息與 chat template 的 BF16 模型。確認其 thinking 控制方式及上下文上限。換模型要重跑同模型的兩個基準，另指定新的輸出檔名。

```bash
python -B run_v3_e.py --model ../models/OTHER --include-baselines --output other_e.jsonl --smoke
python -B run_v3_e.py --model ../models/OTHER --include-baselines --output other_e.jsonl
```

含兩基準共 1500 列。不同 tokenizer 的 token 數可能不同。
