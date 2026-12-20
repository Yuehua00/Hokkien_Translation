# TA-BM25 華台翻譯實驗

本實驗比較大型語言模型進行華語轉台語時，使用隨機選例、BM25 與 TA-BM25 選擇翻譯範例的效果。TA-BM25 根據範例池中華台字詞的變化比例調整檢索權重，讓模型取得更有助於翻譯的範例。

權重的算法是將 BM25 的 IDF 乘上 p = (c + 1) / (d + 2)。d 是華語端含有該字元 bigram 的範例數，c 是其中台語譯文未保留該 bigram 的範例數。所有權重只由範例池估計，不需要額外的模型。

使用 1,000 筆範例池、100 筆開發集及 300 筆獨立測試，測試六個模型，並比較 4-shot、32-shot、提示格式、權重消融與多種子穩定性。

## 主要結果

獨立測試的 32-shot chrF++ 如下。直接照抄華語原文的分數為 53.96。

| 模型 | BM25 | TA-BM25 |
| --- | ---: | ---: |
| Qwen3-4B | 61.19 | 63.72 |
| Qwen3-8B | 62.30 | 65.01 |
| Qwen3-14B | 67.43 | 69.38 |
| Qwen2.5-7B-Instruct | 60.07 | 62.96 |
| Gemma-3-12B-it | 64.96 | 66.35 |
| Llama-3.1-8B-Instruct | 25.44 | 30.40 |

六個模型的分數皆提高，四個 Qwen 模型的提升在配對群組 bootstrap 與 Bonferroni 校正後達顯著，Gemma 與 Llama 則未達顯著。4-shot 下僅 Qwen3-14B 與 Qwen2.5-7B-Instruct 的提升達顯著。低共享漢字分層也觀察到改善，詞表分析顯示台語特徵詞命中增加、華語詞形殘留減少。

評分採自訂字元切分，尚未與 SacreBLEU 交叉驗證。Llama 的 32-shot 輸出有大量截斷（300 句中 BM25 為 178 句，TA-BM25 為 149 句），截斷以空譯文計分。本研究未進行人工盲評，結果主要反映自動指標。

## 專案結構

```text
configs/     實驗組別、詞表與多種子結果的對應
src/         檢索、提示、推論與計分
tests/       核對提示能否重現既有輸出
scripts/     語料清理、切分與早期實驗
data/        語料、範例池、開發集與測試集
results/v3/  各組模型輸出
archive/     各組實驗當時使用的原始腳本
docs/        各組實驗與資料版本的說明
```

## 重現報告數字

以下指令從 `results/v3/` 的既有模型輸出重新計分，不需要 GPU。程式需要 Python 3.9 以上，結果顯示在終端機，不會寫入檔案。

```bash
pip install -r requirements.txt
python src/score.py
```

可用 `--part` 只執行其中一部分。

| 指令 | 內容 |
| --- | --- |
| `python src/score.py --part test` | 獨立測試的 chrF++、BLEU-4、bootstrap 信賴區間、相似度分層與詞彙分析 |
| `python src/score.py --part dev` | 開發集各組分數、範例數量、權重消融與多種子結果 |
| `python src/score.py --part data` | 句長統計、詞項權重實例與檢索重疊 |

Bootstrap 固定使用種子 42，重抽 10,000 次。早期先導實驗未保留完整原始輸出，無法由此腳本重現。

## 執行推論

推論需要支援 BF16 的 CUDA GPU，使用一張或兩張。模型權重請自行下載到 `models/`。

```bash
pip install -r requirements-inference.txt
python src/run.py --experiment T --dry-run
CUDA_VISIBLE_DEVICES=0,1 python src/run.py --experiment T --model models/Qwen3-14B --smoke
CUDA_VISIBLE_DEVICES=0,1 python src/run.py --experiment T --model models/Qwen3-14B
```

`--dry-run` 只建立提示，`--smoke` 只跑第一句。輸出存於 `results/runs/`，中斷後以相同指令續跑。各組設定見 `configs/experiments.json`，說明見 [實驗與目錄索引](docs/repository_layout.md)。

`python tests/test_reproduce_prompts.py` 會重建提示，並與 `results/v3/` 逐筆比對訊息、範例順序及檢索分數。

## 資料來源

語料主要來自薛丞宏製作的 iCorpus 漢字臺羅版，採 CC BY 4.0，詳見 [來源說明](data/raw/icorpus_ka1_han3-ji7-master/README.md)。

教育部臺灣台語常用詞辭典的 `kautian.ods` 與 iCorpus-100 的 `test.parquet` 尚未確認再散布授權，因此未收錄這兩份檔案及其衍生資料。兩者只用於早期實驗和防洩漏檢查，不影響推論與各模型分數。缺少這些檔案時，`--part data` 會略過舊測試集 `splits/test` 的統計。取得方式見 [實驗與目錄索引](docs/repository_layout.md)。
