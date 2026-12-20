# 實驗與目錄索引

## 實驗組別

A、B、D 至 H、R、S、T 組由 `src/run.py` 執行，設定在 `configs/experiments.json`。C 組需要另外的 encoder，模型個別調整的流程也不同，兩者保留原腳本。

| 組別 | 內容 | 執行方式 | 原始腳本（`archive/experiments/`） |
| --- | --- | --- | --- |
| A | 原始提示基準 | `--experiment A` | `v3_dev_a0_a2/` |
| B | 加強提示 | `--experiment B` | `v3_dev_b0_b2/` |
| C | 稠密檢索、RRF、詞項覆蓋、MMR | `run_v3_c.py` | `v3_dev_c1_c4/` |
| D | TA-BM25、覆蓋與重排 | `--experiment D` | `v3_dev_d1_d3/` |
| E | 權重消融與少量範例 | `--experiment E` | `v3_dev_e1_e3/` |
| F | 32 與 64 筆範例 | `--experiment F` | `v3_dev_f1_f4/` |
| G | 跨模型比較 | `--experiment G` | `v3_dev_g0_g4/`、`v3_dev_g0_g4_dual/` |
| H | 16 與 64 筆範例 | `--experiment H` | `v3_dev_h1_h4/` |
| R | 台語轉華語 | `--experiment R` | `v3_dev_r0_r4/` |
| S | 多種子 | `--experiment S` | `v3_queue/` |
| T | 獨立測試 | `--experiment T` | `v3_test_t0_t7/` |
| tuning | 模型個別調整 | `run_all.sh` | `v3_model_tuning/` |
| U、V | 自動分析 | `src/score.py` | 無 |

S 組的 `src/run.py` 會產生全部 2,000 筆。既有的 `queue_results.jsonl` 只有 1,753 筆，其餘沿用 A1、E3_shuffle 及相同提示的結果，對應關係記錄在 `configs/seed_reuse.json`。

## 原始腳本

`archive/experiments/` 保存各組實驗當時的腳本，既有結果的 `script_sha256` 指向這些版本。已合併的組別維持原內容，僅供查證。重複的範例池與輸入檔已移除，若要直接執行，需先將 `data/` 中的對應檔案複製到腳本旁。R 組的輸入方向相反，因此保留自己的資料檔。

C 組與 tuning 的腳本改為讀取 `data/reconstructed_v3/`，可在原目錄執行，檔案雜湊因此與結果中的紀錄不同。各目錄的 README 是當時的操作紀錄，其中的相對路徑以原推論環境為準。

## 資料版本

| 目錄 | 用途 |
| --- | --- |
| `data/reconstructed_v3/` | V3 實驗使用的範例池與開發集 |
| `data/independent_v2/` | T 組使用的獨立測試集 |
| `data/raw/` | 原始語料 |
| `data/processed/`、`data/splits/`、`data/reconstructed/`、`data/independent_v1/` | 歷史版本與審查紀錄 |

`results/v3/` 的檔名保留原樣，也包含單筆試跑的 `v3_dev_g0_g4_gemma-3-12b-it.jsonl`。評分時應核對筆數，不應直接拼接同模型的單卡與雙卡輸出。

## 資料前處理

`scripts/` 保存早期的語料處理與推論程式，執行指令見 [note.md](../note.md)。執行前需補上未收錄的原始檔案。

| 檔案 | 來源 |
| --- | --- |
| `data/raw/icorpus-100/test.parquet` | [Bohanlu/iCorpus-100](https://huggingface.co/datasets/Bohanlu/iCorpus-100) |
| `data/raw/kautian.ods` | [教育部臺灣台語常用詞辭典](https://sutian.moe.edu.tw/zh-hant/siongkuantsuguan/) |

```bash
pip install -r requirements-preprocessing.txt
python scripts/clean.py
python scripts/leakage.py
python scripts/split.py
python scripts/pool.py
python scripts/finalize_pool.py --round 4 --write
python scripts/export_splits.py
```

前四支腳本會重建 `data/processed/` 中未收錄的大型中間檔。人工與模型輔助的審查結果保存在 `*_reviewed.csv`，腳本會直接讀取。

`note.md` 保存早期實驗紀錄，主要結果以 [README](../README.md) 與 `src/score.py` 的輸出為準。
