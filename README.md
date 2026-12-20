# TA-BM25 華台翻譯實驗

本實驗比較大型語言模型進行華語轉台語時，使用隨機選例、BM25 與 TA-BM25 選擇翻譯範例的效果。TA-BM25 根據範例池中華台字詞的變化比例調整檢索權重，讓模型取得更有助於翻譯的範例。

使用 1,000 筆範例池、100 筆開發集及 300 筆獨立測試，測試六個模型，並比較 4-shot、32-shot、提示格式、權重消融與多種子穩定性。

## 主要結果

獨立測試的 32-shot chrF++ 如下。

| 模型 | BM25 | TA-BM25 |
| --- | ---: | ---: |
| Qwen3-4B | 61.19 | 63.72 |
| Qwen3-8B | 62.30 | 65.01 |
| Qwen3-14B | 67.43 | 69.38 |
| Qwen2.5-7B-Instruct | 60.07 | 62.96 |
| Gemma-3-12B-it | 64.96 | 66.35 |
| Llama-3.1-8B-Instruct | 25.44 | 30.40 |

六個模型的分數皆提高，四個 Qwen 模型的提升通過配對群組 bootstrap 與 Bonferroni 校正。低共享漢字分層也觀察到改善，詞表分析顯示台語特徵詞命中增加、華語詞形殘留減少。

評分採自訂字元切分，尚未與 SacreBLEU 交叉驗證。Llama 有大量截斷，且本研究未進行人工盲評，結果主要反映自動指標。

## 重現報告數字

以下指令從 `results/v3/` 的既有模型輸出重新計分，不需要 GPU，只需 Python 3 與 NumPy。結果顯示在終端機，不會寫入檔案。

```bash
pip install numpy
python src/score.py
```

可用 `--part` 只執行其中一部分。

| 指令 | 內容 |
| --- | --- |
| `python src/score.py --part test` | 獨立測試的 chrF++、BLEU-4、bootstrap 信賴區間、相似度分層與詞彙分析 |
| `python src/score.py --part dev` | 開發集各組分數、範例數量、權重消融與多種子結果 |
| `python src/score.py --part data` | 句長統計、詞項權重實例與檢索重疊 |

Bootstrap 固定使用種子 42，重抽 10,000 次。報告附錄 B 的先導實驗未保留原始輸出，無法由此腳本重現。信賴區間與 p 值和 `v3_results.md` 有微小差異，來自群組排列順序，顯著性結論相同。

完整實驗見 [結果報告](v3_results.md)，執行方式見 [整合說明](docs/restructure.md)。資料位於 `data/`，回傳結果位於 `results/v3/`。

語料主要來自薛丞宏製作的 iCorpus 漢字臺羅版，採 CC BY 4.0，詳見 [來源說明](data/raw/icorpus_ka1_han3-ji7-master/README.md)。`kautian.ods` 與 `test.parquet` 的再散布授權仍待確認。
