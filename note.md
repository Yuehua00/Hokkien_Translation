# 先導實驗
[toc]

## 題目

* RQ1 — In-Context Information Selection
    How do different types of in-context information affect Mandarin-to-Taiwanese Hokkien translation quality?
    不同類型的上下文資訊如何影響華語至台語的翻譯品質？

* RQ2 — High-resource Language Pivoting
  Does introducing English as a high-resource pivot language improve Mandarin-to-Taiwanese Hokkien translation compared to direct translation?
  引入英文作為高資源中介語言，是否能比直接翻譯更有效提升華語至台語的翻譯品質？

### 實驗組別

| ID | Method | 翻譯路徑 | 優先度 |
|---|---|---|---|
| A0 | Zero-shot | 華 → 台 | 必做 |
| A1 | Random Few-shot | 華 → 台 | 必做 |
| A2 | Retrieval Few-shot | 華 → 台 | 必做 |
| A3 | Dictionary | 華 → 台 | 必做 |
| A4 | Pivot Zero-shot | 華 → 英 → 台 | 必做 |
| A5 | Pivot + Retrieval | 華 → 英 → 台 | 延伸 |
| A6 | Pivot + Dictionary | 華 → 英 → 台 | 延伸 |

## TODO list

## 資料集

### Development Set
*調整實驗，而非報告最終成績*
* 用處 : 調整 Prompt、選擇 Few-shot 數量、決定檢索方法、測試評估程式。
  
[iCorpus 臺華平行新聞語料庫](https://github.com/Taiwanese-Corpus/icorpus_ka1_han3-ji7?utm_source=chatgpt.com) 從中挑選並確認 50 筆品質良好的語句，獨立於正式測試集與 ICL 範例庫。

### Test Set
*衡量模型的最終翻譯表現*

[iCorpus-100](https://huggingface.co/datasets/Bohanlu/iCorpus-100?utm_source=chatgpt.com)

數量 100 句


* 擴充｜iCorpus 完整新聞語料庫

    建議額外挑選 500–1,000 筆，並確認語意對齊、翻譯品質及漢字書寫形式。原始資料包含自動標記與人工修正欄位，因此不能直接假設所有漢字資料都是高品質的參考譯文。

### Demonstration Pool（ICL 範例庫）
*讓模型在翻譯前參考其他翻譯範例*

[iCorpus 臺華平行新聞語料庫漢字臺羅版](https://github.com/Taiwanese-Corpus/icorpus_ka1_han3-ji7?utm_source=chatgpt.com)


#### Duplicate Analysis

| Method | Duplicate Count | Unique Pairs |
|---|---:|---:|
| Original | 2,559 | 61,551 |
| Unicode NFC Normalization | 2,559 | 61,551 |
| Whitespace Removal | 2,613 | 61,497 |

初步觀察發現，額外辨識出的重複配對主要來自斷詞方式及標點符號前的空白差異。

Cleaning Policy：

- 移除完全重複的華台配對。
- 經確認僅存在空白差異的配對，只保留一筆。
- 保留具有不同翻譯用字的合理譯文變體。
- 去除空白後的文字僅作為去重判斷依據，不直接覆蓋原始語料。

### Bilingual Dictionary（雙語詞典）
*提供模型詞彙層級的翻譯知識*

* 首選 : [教育部臺灣台語常用詞辭典](https://sutian.moe.edu.tw/zh-hant/siongkuantsuguan/?utm_source=chatgpt.com)
  * 官方編輯規範
  * 台語漢字及台羅等資料
  * 適合建立品質較一致的詞彙庫
  * ODS 可以透過 Python 或試算表讀取
* 次選 : [iTaigi 華台對照典](https://github.com/ChhoeTaigi/ChhoeTaigiDatabase?utm_source=chatgpt.com)
  * 已確認包含華文、漢羅、台羅、白話字等欄位
  * 適合自動化檢索
  * 但需注意漢羅混寫及詞彙品質


### Exploratory Data Analysis (EDA) 探索性資料分析

#### 1. Dataset Overview｜資料集概況

- Dataset：iCorpus 臺華平行新聞語料庫
- Domain：News
- Source Language：Mandarin Chinese
- Target Language：Taiwanese Hokkien
- Source File：`原始華語.txt`
- Target File：`自動標人工改漢字.txt`
- Total Pairs：64,110

#### 2. Data Integrity｜資料完整性

| Item | Count |
|---|---:|
| Source | 64,110 |
| Target | 64,110 |
| Missing Values | 0 |
| Empty Strings | 0 |

華語與台語資料筆數一致，未發現缺失值或空字串，但筆數一致不代表語意完全對齊。

#### 3. Duplicate Analysis｜重複資料分析

| Method | Duplicate Count | Remaining Pairs |
|---|---:|---:|
| Exact Matching | 2,559 | 61,551 |
| NFC Normalization | 2,559 | 61,551 |
| Whitespace Removal | 2,613 | 61,497 |

**Findings**

- 完全重複的資料約占原始語料的 3.99%。
- 移除空白後，額外辨識出 54 筆重複配對。
- 空白差異主要來自斷詞方式及標點符號前的空格。
- 部分相同華語原文具有不同台語譯文，可能是合理翻譯變體，也可能是轉寫錯誤。

**Decision**

使用 NFC 正規化及移除空白後的華台配對作為去重依據，但保留原始文字內容。

#### 4. Script Analysis｜文字系統分析

| Item | Count | Percentage |
|---|---:|---:|
| Contains ASCII Latin Letters | 1,060 | 1.653% |
| Possible Numbered Romanization | 152 | 0.237% |
| Special Character Candidates | 911 | 1.421% |

**Findings**

台語譯文並非完全以漢字呈現，包含以下文字形式：

- 外語專有名詞：Italy、Dalai、Atayal
- 英文縮寫及品牌：NBC、Google Earth
- 外來詞：blog、kuso
- 數字聲調拼音：phu5-phio3、suai3-thuan5
- 特殊組字及轉寫符號：⿰、⿳、＊
- 注音及日文混寫

**Limitations**

- ASCII 字母篩選無法涵蓋所有羅馬字形式。
- 數字聲調拼音的正規表示式可能誤判 H1N1 等英數組合。
- 特殊組字符號不一定代表亂碼或轉寫錯誤。
- 各類資料可能互相重疊。

**Decision**

暫時保留合理的混寫形式，並建立標記欄位，供後續篩選與分析使用。

#### 5. Length Ratio Analysis｜長度比例分析

Length Ratio = Target Character Length / Source Character Length

華語及台語字元長度皆以移除空白後的文字計算。

| Statistic | Value |
|---|---:|
| Mean | 1.015782 |
| Standard Deviation | 0.089408 |
| Minimum | 0.125 |
| Q1 | 1.000 |
| Median | 1.000 |
| Q3 | 1.000 |
| Maximum | 3.500 |

##### Length Ratio Outliers

| Threshold | Count |
|---|---:|
| Ratio < 0.7 | 12 |
| Ratio < 0.8 | 66 |
| Ratio < 0.9 | 983 |
| Ratio > 1.2 | 1,423 |
| Ratio > 1.5 | 413 |
| Ratio > 2.0 | 51 |

**Findings**

- 華台字元長度比例主要集中於 1 附近。
- 過低的比例可能來自翻譯遺漏或合理的語言精簡。
- 過高的比例可能來自羅馬字拼音、外語專有名詞或特殊轉寫符號。
- 長度比例無法直接反映翻譯品質。

**Decision**

暫定將 Ratio < 0.7 或 Ratio > 2.0 的資料標記為長度異常候選，共 63 筆原始資料，進行人工檢查而非直接刪除。

#### 6. Quality Inspection｜翻譯品質檢查

Sampling Method：

- Random Sampling
- Sample Size：30
- Random Seed：42
- Sampling Pool：Exact Deduplicated Dataset

**Observed Issues**

| Issue | Source | Target |
|---|---|---|
| Translation Omission | 爭取穿的自由，學生集體脫褲抗議 | 爭取 |
| Lexical Noise | 直昇機 | 得生機 |
| Lexical Noise | 繩紋陶文化 | 繩紋瓷文化 |
| Semantic Drift | 寵物 | 狗貓仔 |
| Missing Characters | 被卡在大水溝的欄杆裡 | 乞＊＊的＊ |

上述案例來自隨機抽樣及前述異常資料檢查。

**Findings**

iCorpus 存在以下潛在資料品質問題：

- Translation Omission：翻譯遺漏
- Lexical Noise：詞彙雜訊
- Semantic Drift：語意偏移
- Script Inconsistency：書寫系統不一致
- Missing Characters：疑似缺字

隨機抽樣僅用於探索資料品質問題，不作為整體語料錯誤率的估計依據。

### Data Cleaning Policy｜資料清理策略

#### 1. Cleaning Rules

| Item | Action |
|---|---|
| Missing Values | Remove |
| Empty Strings | Remove |
| Exact Duplicates | Remove |
| Whitespace Duplicates | Remove |
| Unicode Normalization | NFC |
| English Proper Nouns | Keep |
| Romanization | Keep & Flag |
| Special Characters | Keep & Flag |
| Length Outliers | Flag & Review |
| Confirmed Translation Errors | Remove |
| Reasonable Translation Variants | Keep |

#### 2. Metadata Fields

預計建立以下欄位，以利後續資料篩選及追蹤。

| Field | Description |
|---|---|
| pair_id | 資料配對識別碼 |
| source_zh | 原始華語文字 |
| target_nan | 原始台語文字 |
| source_normalized | 正規化華語文字 |
| target_normalized | 正規化台語文字 |
| source_char_length | 華語非空白字元長度 |
| target_char_length | 台語非空白字元長度 |
| length_ratio | 華台字元長度比例 |
| has_latin | 是否包含 ASCII 拉丁字母 |
| possible_romanization | 是否包含疑似數字聲調拼音 |
| has_special_chars | 是否包含指定特殊字元 |
| is_length_outlier | 是否為極端長度比例候選 |

#### 3. Dataset Quality Control

| | Example Pool | Development Set |
|---|---|---|
| Purpose | ICL Examples | Experiment Development |
| Quality Requirement | High | Higher |
| Manual Inspection | Prioritize Flagged Samples | Inspect All Selected Samples |
| Script Variation | Allowed | Consistent with Output Specification |

Development Set 的參考譯文應具有較高的可靠性，以降低語料品質對實驗方法比較的影響。Example Pool 亦應避免明顯錯誤的示例干擾模型。

#### 4. Data Leakage Prevention

- 排除與 iCorpus-100 Test Set 重疊的資料。
- 檢查完全重複、正規化重複及近似重複資料。
- 確保 Example Pool 與 Development Set 不重疊。
- 相同華語原文的不同譯文應分配至同一資料子集，避免資料洩漏。



## 實驗記錄分析

### 2026-12-15｜交接盤點與 Example Pool 校驗

- 依交接檔第 7 節接手，保留既有 EDA、清理、Development Set 與 Example Pool 草稿。
- 原始華語與台語各 64,110 行。`icorpus_review_log.csv` 有 61,497 筆去重配對，`icorpus_cleaned.csv` 已排除 16 筆 `remove`，實際為 61,481 筆。Eligible 有 61,354 筆，排除 473 筆測試集潛在重疊後為 60,881 筆。
- Development Set 為審查紀錄中的 100 筆 `keep`。華語非空白長度平均 12.57 字，樣本標準差 3.90。Test Set 有 100 筆。
- Example Pool 的 1,000 筆草稿皆屬於 59,699 筆合格候選。草稿、Development Set 和 Test Set 各自的 ID 與正規化華語原文均唯一，華台文字皆非空。三組兩兩檢查，正規化 source/target exact overlap、華語雙向 substring、去標點 substring 及既有 fuzzy 規則皆未命中。
- 採完整校驗。兩份既有 reviewed CSV 共 103 筆，ID 互不重疊，原文與譯文均吻合草稿。基準合併結果為 75 筆 `keep`、14 筆 `remove`、14 筆 `uncertain`，留下 897 筆待審。
- 第一批逐筆審查草稿待審名單前 50 筆。LLM 輔助審查記錄每筆理由，得 39 筆 `keep`、5 筆 `remove`、6 筆 `uncertain`。合併後共 153 筆已審，其中 114 筆 `keep`、19 筆 `remove`、20 筆 `uncertain`，另有 847 筆草稿待審及 58,699 筆未抽取候選。這批依草稿順序處理，未用於估計整體錯誤率。
- 在 `hokkien` 環境執行 `python -B scripts/finalize_pool.py --write` 可驗證審查 ID、原文及譯文，並輸出審查紀錄與待審快照。第一批結果在 `data/splits/example_pool_initial_batch01_reviewed.csv`，合併快照為 `data/splits/pool_review_log_batch01.csv` 和 `data/splits/example_pool_pending_review_batch01.csv`。
- 待完成草稿校驗後才抽取替補。預定使用既有候選、排除曾抽取 ID，替補第一輪 seed 為 44，後續每輪遞增 1。替補也需逐筆審查，直至 1,000 筆 `keep`。最終輸出、翻譯 smoke test 及正式評估尚待進行。

### 2026-12-15｜完成 Example Pool 與最終資料匯出

草稿 1,000 筆已全數校驗，含原有 103 筆紀錄。最終草稿判定為 782 筆 `keep`、123 筆 `remove`、95 筆 `uncertain`。後續替補均逐筆做 LLM 輔助校驗並記錄理由。未審與存疑資料沒有納入最終 Example Pool。

| 替補輪次 | Seed | 抽取 | Keep | Remove | Uncertain | 累計可用 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 44 | 218 | 160 | 34 | 24 | 942 |
| 2 | 45 | 58 | 49 | 8 | 1 | 991 |
| 3 | 46 | 9 | 5 | 2 | 2 | 996 |
| 4 | 47 | 4 | 4 | 0 | 0 | 1,000 |

替補使用原有 59,699 筆候選，按既有篩選規則取華語 source key 唯一的候選，並以無放回方式抽樣。所有輪次合計審查 1,289 個不同 ID，最終納入 1,000 筆，排除 167 筆 `remove` 與 122 筆 `uncertain`。剩下 58,410 筆候選未抽取。最終池與全部 128 筆 development 審查 ID 沒有交集。

- `python -B scripts/finalize_pool.py --round 4 --write` 可重建最終審查紀錄、排除清單及 `example_pool_final.csv`。
- `python -B scripts/export_splits.py` 先驗證再匯出 `example_pool.jsonl`、`development.jsonl` 與 `test.jsonl`。保留原始 ID 與文字。Test 匯出僅讀取 ID、ZH、HAN。交給推論程式的 development/test 輸入只有 ID 和華語原文，兩組台語參考譯文均另存。
- 已核對 1,000／100／100 筆、集合內 ID 與正規化 source key 唯一、文字非空，且三組兩兩檢查的 source/target exact overlap、source 雙向 substring、去標點 substring 和 fuzzy 比對均未命中。已獨立驗證輸入與參考可按 ID 還原匯出列，並重算 `manifest.json` 中的輸出 SHA-256。

資料準備已完成。翻譯 smoke test、正式推論與評估尚未執行，模型及推論環境、few-shot 數量、檢索、字典及評估方法待確認。

### A3｜字典 exact match 與開發集驗證

- 使用教育部《臺灣台語常用詞辭典》文字 ODS 的「詞彙比較」工作表。`data/raw/kautian.ods` 的 SHA-256 為 `791ecc056d0c8a536a93debe908fcefb54eb248893b41c7f010e56f4a50c4d89`。原始詞條保留華語詞目、台語漢字、腔別及臺羅，來源採 CC BY-ND 3.0 TW。[官方下載頁](https://sutian.moe.edu.tw/zh-hant/siongkuantsuguan/) · [版權聲明](https://sutian.moe.edu.tw/zh-hant/piantsip/pankhuan-singbing/)
- 對華語輸入與字典查詢詞套用 NFC 及去空白。使用至少兩字的華語詞目，從左到右優先匹配同一起點最長的詞，不重疊。相同漢字候選合併並保留各腔音資料，共 880 個可檢索華語鍵。候選排列是固定的字串排序，沒有語意排名。
- 開發集 100 句中有 18 句命中，共 20 個片段。已驗證輸出逐筆保留原 ID 及原文，命中位置對應正規化文字，片段皆至少兩字且互不重疊。檢索只讀取 `development_inputs.jsonl`，沒有讀取開發集參考譯文或測試集。
- 已按華語句意瀏覽全部命中。例：自我身分描述的「自己 → 家己」、可否購買的「可以 → 會使／會當」、前往看診的「醫院 → 病院／醫院」有合適候選。多義或稱謂有噪音，例如「杜小姐」的「查某囡仔」偏向女孩，「xx姊仔」含占位字樣，「不會孤單」可用「袂」，「袂曉」偏向不懂或不會做。片段匹配也會把「火車站」只命中「火車」。此步保留原候選，尚未用模型生成譯文。
- 重現指令為 `python -B scripts/dictionary_lookup.py --inputs data/splits/development_inputs.jsonl --output results/development_dictionary_hits.jsonl`。18% 是詞典字串覆蓋率，尚無 A3 翻譯品質實測。

### A3｜簡短釋義擴充

- 新版用 ODS 詞目 ID 對接「詞目」與「義項」，將 2–5 個漢字的簡短釋義或完整列舉詞組加入華語檢索鍵。台語候選來自原始漢字詞目。保留原「詞彙比較」對譯，並記錄候選來自明確對譯或義項釋義，以及義項 ID 和原文。最長、非重疊、兩字以上 exact match 規則沿用。增加 8,426 個華語檢索鍵。
- 開發集字串命中由 18／100 增至 74／100，增加 56 句。依華語原句逐筆檢查全部新增命中，以至少有一個候選可在該句傳達命中詞的意思為合適。LLM 輔助審查結果是 45／56（80.4%）有合適候選、6／56（10.7%）存疑、5／56（8.9%）未找到合適候選。這 45 句占開發集 45%，只計舊版未命中的句子。原先 18 句未納入本輪新增命中的分母。
- 56 句中有 9 句觀察到一般詞界問題、2 句有機關名或地名內部誤配。這些是句級觀察，包含同時有可用候選的句子。例如「淡水河」內的「淡水 → 汫水」及「國家 名單」中跨詞的「國家名 → 法」。下一個可比較的變因是對釋義新增命中加入詞界檢查，並保留原規則的輸出作比較。專名過濾先針對已辨識的專名片段評估；未對正式設定啟用任何過濾。詞界也無法處理「政府 → 檔」等詞義誤配。
- 在 `hokkien` 環境執行 `python -B scripts/dictionary_lookup_expanded.py`。輸出位於 `results/development_dictionary_hits_expanded.jsonl`，逐句審查位於 `results/development_dictionary_expansion_review.csv`。此次未讀取參考譯文或測試資料，亦未執行翻譯生成。

### A3｜釋義命中的詞界過濾比較

- `python -B scripts/dictionary_lookup_boundary.py` 使用語料既有分詞空白及標點定位詞界。只有簡短釋義候選要求起點與終點都在詞界。先過濾再挑最長不重疊的片段，使被擋下的長詞不會遮住較短的合格片段。未加入專名過濾。已驗證原有明確對譯候選及其位置全保留，未過濾輸出仍可重現原條件。
- 開發集以「至少一個合乎句意的候選」計句級可用性。過濾前字串命中 74／100，確認可用 63／100，占命中句 63／74（85.1%）；過濾後字串命中 62／100，確認可用 54／100，占命中句 54／62（87.1%）。過濾前 6 句存疑、5 句有命中但無可用候選；過濾後 7 句存疑、1 句有命中但無可用候選。存疑未納入可用分子。
- 僅看原 A3 未命中的 56 句，過濾前有 45 句確認可用（45／56，80.4%）；過濾後有 44 句仍命中，其中 36 句確認可用（36／44，81.8%，或以相同 56 句為分母為 36／56，64.3%）。
- 有 35 句移除至少一個候選；其中 19 句確定誤刪至少一個有用候選、13 句移除項判為雜訊、3 句存疑。例：「研究員」內的「研究 → 稽考」被擋下，但「詐騙集團」內的「詐騙 → 拐騙」與合寫段落中的「邊界 → 界限」也被擋下。可用命中句淨減 9 句，建議正式 A3 採未過濾擴充版，保留詞界版供比較。
- 過濾輸出在 `results/development_dictionary_hits_boundary.jsonl`，比較與誤刪審查在 `results/development_dictionary_boundary_review.csv`。這些是開發集候選的 LLM 輔助句意判定，尚無翻譯生成結果。

### 開發集｜Qwen3-8B 五組結果與正式設定

Qwen3-8B 以 BF16、關閉 thinking、greedy decoding、最多 256 個新 token 完成 100 句開發集的 A0–A4。A1 和 A2 共用 1,000 筆 Example Pool 與 `k=4`。A1 用 seed 42 為基礎逐句固定抽樣。A2 使用 NFC 正規化、去空白標點的華語字元 bigram BM25，`k1=1.5`、`b=0.75`，同分按 Example Pool ID 排序。11 句有至少一筆零分範例。

| 條件 | corpus chrF（100 句） | corpus chrF（共同成功 99 句） |
|---|---:|---:|
| A0 無提示直譯 | 48.49 | 48.68 |
| A1 隨機範例 | 54.50 | 54.32 |
| A2 BM25 檢索範例 | 65.17 | 65.21 |
| A3 字典提示加職稱與地名過濾 | 44.11 | 44.22 |
| A4 英文中介 | 18.83 | 18.88 |

chrF 初算使用 NFC、去空白、字元 1–6 gram、β=2。A0 的 ID 28546 發生重複生成並在 256 tokens 截斷，100 句主比較視為空譯文。A3 無失敗。五組的模型檔紀錄、推論版本、生成參數及開發集 ID 已核對一致。

- A2 較 A1 高 10.67 分；逐句較高 57、持平 35、較低 8。ID 63828 出現直接抄入最後一筆檢索範例譯文的錯誤。
- 定案 A3 使用簡短釋義擴充、情境提示、職稱及地名內部命中的釋義候選過濾。71 句有命中，該子集 A0 為 45.29、A3 為 38.98；其餘 29 句 A0 與 A3 譯文一致。錯誤例是「值得推廣」譯成「和推廣」。
- A4 較 A0 低 29.66 分。英文中介曾把「虎尾」譯為 Hualien，後續台語譯成「花蓮」。A1、A2、A4 的實測檔耗時欄位為空，無法由這份結果比較速度。
- 正式測試固定上述五個條件，在同一個 Qwen3-8B checkpoint 執行。用 `python -B scripts/run_test_a0_a4.py --dry-run` 離線驗證，正式指令加 `--model models/Qwen3-8B`。推論輸入讀取 `data/splits/test_inputs.jsonl`，評分時再由 `test_references.jsonl` 按 ID 對齊。正式測試已完成，結果見下節。

### 開發集｜A2＋A3 組合對照

A2＋A3 沿用 A2 的四筆 BM25 範例，再於待譯句後加入定案 A3 的詞彙提示。100 筆均完成。逐筆核對範例 ID、順序、分數和詞彙候選均與各自的單一條件一致。

| 開發集範圍 | A2 檢索範例 | A3 字典提示 | A2＋A3 |
|---|---:|---:|---:|
| 全部 100 句 | 65.17 | 44.11 | 51.72 |
| 字典命中 71 句 | 63.47 | 38.98 | 44.31 |

組合版相對 A2 的全體 corpus chrF 下降 13.45 分。在有字典提示的 71 句中，逐句 chrF 較高 13 句、持平 9 句、較低 49 句。其餘 29 句的 prompt 與譯文和 A2 一致。組合有時採用合適詞彙，例如「顏色 → 色水」，也會重現字典誤配，例如「值得推廣 → 和推廣」。這組以 `scripts/run_dev_a2_a3_combined.py` 執行，輸出為 `development_a2_a3_combined_qwen3_8b.jsonl`，用於開發集對照。

### 正式測試｜Qwen3-8B A0–A4 與華語照抄對照

已核對 `test_a0_a4_qwen3_8b.jsonl` 包含 500 筆台語結果與 100 筆英文中介。測試 ID、華語文字、詞典與輸入檔雜湊均核對一致。A2 的 ID 86 觸及 256 個新 token 上限，主表以空譯文計入，其餘生成結果均正常結束。附列共同成功的 99 句，以檢查截斷是否改變比較。

| 條件 | corpus chrF（100 句） | corpus chrF（共同成功 99 句） |
|---|---:|---:|
| 華語原文直接照抄 | 39.29 | — |
| A0 無提示直譯 | 29.49 | 29.51 |
| A1 隨機範例 | 32.16 | 32.28 |
| A2 BM25 檢索範例 | 34.84 | 35.98 |
| A3 字典提示加職稱與地名過濾 | 29.62 | 29.51 |
| A4 英文中介 | 12.93 | 12.88 |

所有分數沿用開發集 chrF 設定（NFC、去空白、字元 1–6 gram、β=2）。照抄對照以華語原句直接對照台語參考譯文，只計算完整 100 句的分數。

#### 研究結論與適用範圍

- **RQ1｜範例檢索。** 在這個 Qwen3-8B、Example Pool、`k=4` 及固定生成設定下，A2 的測試集 chrF 比 A1 高 2.67 分、比 A0 高 5.34 分。A2 對 A1 的逐句比較有 69 句較高、11 句持平、20 句較低。結果支持 BM25 選例在此設定下提高參考譯文的字元重疊。開發集中也有複製整句範例的失敗案例。
- **RQ1｜字典提示與組合。** 正式 A3 和 A0 僅差 0.13 分，逐句各有 48 句較高、48 句較低、4 句持平。在 96 句有字典提示的子集，A3 為 29.50、A0 為 29.37。其餘 4 句輸出一致。這次字典提示的整體 chrF 與直譯相近。組合版在開發集低於 A2，組合效果的觀察範圍限於開發集。
- **RQ2｜英文中介。** A4 較 A0 低 16.56 分，100 句有 98 句逐句 chrF 較低。在這個同模型的兩階段設定下，英文中介的表面重疊表現低於直接翻譯。已觀察到英文中介遺失或改寫資訊並傳入台語輸出，例如開發集的「虎尾 → Hualien → 花蓮」。
- **全體譯文品質。** 華語照抄的 chrF 高於所有五組，顯示共享漢字本身能產生相當程度的字元重疊。chrF 可描述與單一參考的字面接近程度。台語自然度、語意忠實度與統計顯著性仍待獨立驗證，解讀限於這次模型、資料及設定。
