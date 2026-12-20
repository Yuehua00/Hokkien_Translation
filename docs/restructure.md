# 整合後的使用方式

根目錄的 `before_restructure.zip` 是整理前完整備份。所有舊程式保存在 `archive/experiments/`，早期資料處理在 `archive/preprocessing/`，論文及編譯產物在 `archive/paper/`。

`src/core.py` 共用雙 GPU 推論、BM25、TA-BM25、提示建構與續跑邏輯。`src/run.py` 搭配 `configs/experiments.json` 提供 test、cross_model、shots 三組入口。三組已核對提示與範例選擇和原始程式一致。reverse 暫由封存的 R 程式執行，其餘 A～F、S 與 tuning 也保留原入口。這些歷史入口的目錄內仍保留所需資料副本。

```bash
python src/run.py --experiment test --dry-run
python src/run.py --experiment cross_model --dry-run
python src/run.py --experiment shots --dry-run
CUDA_VISIBLE_DEVICES=0,1 python src/run.py --experiment test --model models/Qwen3-14B
```

新結果存於 `results/runs/`，既有結果在 `results/v3/`。新入口記錄新的程式與資料雜湊，不將舊輸出當作續跑檔。所有模型可使用相同命令依序執行，每次僅啟動一個程序。

`data/` 保留既有建置程式依賴的歷史版本與路徑，尚未刪除重複資料。舊目錄索引與結果報告的歷史相對連結可能指向整理前位置，查找時加上 `archive/experiments/`。原始研究記錄保留不改寫。
