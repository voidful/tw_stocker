# TW Stock Data

台灣市場 OHLCV 歷史資料集與靜態資料瀏覽器。這個 repository 只保存、驗證與呈現原始資料。

資料瀏覽器：[https://voidful.github.io/tw_stocker/](https://voidful.github.io/tw_stocker/)

[測試](tests) · [網頁原始檔](index.html)

## 內容

- `data/*.csv`：以股票／ETF 代號分檔的 OHLCV 資料。
- `data/manifest.json`：每個 CSV 的欄位、時間範圍、筆數、檔案大小與 SHA-256。
- `index.html`：可搜尋代號、檢視資料涵蓋範圍及瀏覽近期 K 線資料的靜態頁面。
- `scripts/build_catalog.py`：從 CSV 重建或驗證 manifest。

manifest 內的總檔數、總筆數與資料日期會隨資料內容自動計算，避免 README 出現過期快照。

## CSV 格式

repo 目前包含兩種原始格式：

```text
Date,Open,High,Low,Close,Adj Close,Volume
```

```text
Datetime,Open,High,Low,Close,Volume,Dividends,Stock Splits[,Capital Gains]
```

日期時間保留檔案原有的時區表示。不同代號可能有不同的資料起訖日與欄位組合，使用前請先查閱 [`data/manifest.json`](data/manifest.json)。

## 使用資料

直接下載單一代號到目前資料夾。在瀏覽器也可搜尋全形或半形代號，按 Enter 預覽，或用 [0050 的固定連結](https://voidful.github.io/tw_stocker/#0050)開啟。

```bash
curl -fLO https://raw.githubusercontent.com/voidful/tw_stocker/main/data/0050.csv
```

Python 標準函式庫讀取：

```python
import csv

with open("0050.csv", newline="", encoding="utf-8") as file:
    first = next(csv.DictReader(file))
    print(first.get("Datetime") or first["Date"], first["Close"], first["Volume"])
```

若已取得完整倉庫，檔案位於 `data/0050.csv`。以下指令在倉庫根目錄執行。

```bash
python scripts/build_catalog.py
python scripts/build_catalog.py --check
```

`--check` 會驗證檔名、支援的欄位結構、首末資料列、筆數與 SHA-256，且不修改檔案。

## 核對重複時間與不同收盤值

**SHA-256 相同只能確認檔案內容相符。** 原始列保留來源端重複與修訂，時間欄不能直接當成唯一鍵。例如 2330 在 2025-05-13 03:15:00 UTC 同時有 974 和 975 兩個收盤值。這裡不代為選定哪一列正確，也不把重複列的成交量加總。

[逐檔檢查結果](data/quality.json) 記錄各 CSV 的雜湊和統計。網頁在代號預覽處顯示同一份結果。檢查盤中資料時，帶有不同 UTC 偏移量的同一瞬間只算一個時間點。日資料使用日期。各欄位的定義如下。

| 欄位 | 計算方式 |
|---|---|
| `unique_timestamps` | 不同時間點數 |
| `repeated_timestamps` | 至少出現兩次的時間點數 |
| `extra_rows` | 原始列數減去不同時間點數，包含價格不同的列 |
| `conflicting_close` | 有兩種以上有效收盤值的時間點數，按數字比較 |
| `missing_close` | 收盤值為空或非有限數值的列數 |

只有欄名的檔案在 `summary.empty_files` 計數。未發現收盤衝突也不代表其他欄位一致。需要逐列查證時，用 Python 3.11 以上版本從倉庫根目錄執行。第一個命令僅需清單和所選 CSV，會列出有衝突的原始行號、時間和收盤值。其餘兩個命令需要完整資料集。

```bash
python scripts/audit_timestamps.py --ticker 2330
python scripts/audit_timestamps.py --check
python scripts/audit_timestamps.py --build
```

`--check` 重新計算並核對檢查結果，已註記的衝突不會造成驗證失敗。更新 CSV 時，先重建 manifest，再用 `--build` 更新檢查結果。兩個腳本都不修改 CSV。

## 資料聲明

資料可能包含延遲、缺漏、來源端修正或格式差異。此 repo 僅供資料存取與展示；任何使用者都應自行核對資料授權、正確性及適用性。
