# 目錄索引

本次保留原有目錄位置，以維持腳本相對路徑及輸入雜湊。部分推論包解壓後有雙層目錄。

| 實驗 | 執行程式 |
| --- | --- |
| A 原始提示基準 | `v3_dev_a0_a2/run_v3.py` |
| B 加強提示 | `v3_dev_b0_b2/run_v3_b.py` |
| C 檢索策略 | `v3_dev_c1_c4/run_v3_c.py` |
| D 翻譯敏感度 | `v3_dev_d1_d3/run_v3_d.py` |
| E 消融 | `v3_dev_e1_e3/run_v3_e.py` |
| F 範例數量 | `v3_dev_f1_f4/v3_dev_f1_f4/run_v3_f.py` |
| G 跨模型 | `v3_dev_g0_g4/v3_dev_g0_g4/run_v3_g.py` |
| G 雙 GPU | `v3_dev_g0_g4_dual/run_v3_g_dual.py` |
| H 14B 範例數量 | `v3_dev_h1_h4/v3_dev_h1_h4/run_v3_h.py` |
| R 反向翻譯 | `v3_dev_r0_r4/v3_dev_r0_r4/run_v3_r.py` |
| 模型個別調整 | `v3_model_tuning/run_tuning.py` |
| S 多種子 | `v3_queue/v3_queue/run_queue.py` |
| T 正式測試 | `v3_test_t0_t7/v3_test_t0_t7/run_test.py` |
| U、V 自動分析 | `v3_results.md` 第 9、10 節 |

`scripts/` 保存早期處理與推論程式。`data/processed/`、`data/splits/`、`data/reconstructed/` 和 `data/independent_v1/` 是歷史版本，應依 V3 報告選用正確資料。

正式回傳檔集中在 `results/v3/`，檔名保留原樣。單筆 smoke 或未完成結果亦保留，評分時應核對筆數，不應直接拼接同模型的單卡與雙卡輸出。

`note.md` 和 LaTeX 報告保存早期實驗，最新彙整以 `v3_results.md` 為準。編譯產物及模型權重由 `.gitignore` 排除，語料與 JSONL 結果保留。
