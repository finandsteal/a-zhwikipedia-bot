# 實驗紀錄：把「所有被回退的臨時/新帳號編輯」加入訓練

日期：2026-11-14  
基線模型：`artifacts/`（train 3,091 / val 545 / test 1,125）  
共同測試集：`2026-11-05` 之後的 1,726 筆（1,016 正、710 負），其中 601 筆是新增的臨時/新帳號正樣本。

## 1. 做法

`tools/build_tempnew.py`：

1. 重新抓 35 天內所有帶 `mw-reverted` 的主命名空間編輯（pool 3,487 筆，已排除基線資料集既有 revid）。
2. 查 `list=users&usprop=registration|editcount`：
   - 臨時帳號：`~2026-...`；
   - 新帳號：註冊 ≤ 30 天，或 editcount ≤ 50（以收集當下為準）。
3. 保留 **所有** 符合條件的正樣本，不抽樣：2,387 筆候選，成功取得 diff 2,287 筆。
4. 與基線合併成 `data/dataset_tempnew.jsonl`（7,177 筆）。

分布：

| 類型 | 數量 |
|---|---|
| 基線 rows | 4,890 |
| 新增 temp/new rows | 2,287 |
| 合併後 | 7,177 |
| 新增中的臨時帳號 | 1,620 rows（875 個帳號） |
| 新增中的新帳號 | 667 rows（209 + 62 個帳號） |

## 2. 變體

| 變體 | 資料 | 額外正樣本權重 | artifacts |
|---|---|---|---|
| baseline | 原始 4,890 | — | `artifacts/` |
| all_tempnew_w0.8 | 全部 2,287 筆 | 0.8 | `artifacts_tempnew/` |
| temp_only_w0.8 | 只留 `~` 臨時帳號（1,620 筆） | 0.8 | `artifacts_temp_only/` |
| all_tempnew_w0.3 | 全部 2,287 筆 | 0.3 | `artifacts_tempnew_low/` |
| strong_flags_w0.8 | 只留有 blanking/ref/category/template/heading/table/threat/spam/profanity/vandal/repeated/digit 規則訊號的 361 筆 | 0.8 | `artifacts_tempnew_filtered/` |

## 3. 同一測試集比較

自動門檻由各模型自己的 validation 選出；`P@.95` 是固定 0.95 門檻。

| 變體 | auto | P@auto | R@auto | AP | P@.95 | R@.95 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.8897 | **1.0000** | 0.6585 | 0.9784 | **1.0000** | 0.5551 |
| all_tempnew_w0.8 | 0.8866 | 0.9884 | 0.7530 | 0.9782 | 0.9970 | 0.6555 |
| temp_only_w0.8 | 0.8368 | 0.9874 | 0.7687 | 0.9773 | 0.9963 | 0.5325 |
| all_tempnew_w0.3 | 0.8398 | 0.9884 | 0.7530 | **0.9785** | 0.9984 | 0.6142 |
| strong_flags_w0.8 | 0.8594 | 0.9933 | 0.7333 | 0.9746 | 0.9982 | 0.5364 |

### 只看新增的 temp/new 測試列（601 正 + 710 負）

| 模型 | P | R |
|---|---:|---:|
| baseline | **1.0000** | 0.6656 |
| all_tempnew_w0.8 | 0.9811 | **0.7754** |

## 4. 結論

- 加入所有 temp/new 後，**recall 上升約 9–11 個百分點**（在 temp/new 子集上），但 **precision 掉到 0.988**，低於 0.99 目標；VIP holdout precision 也從 1.0 掉到 0.91。
- 只加臨時帳號、降低權重、只加高規則訊號樣本，**都無法同時保住 precision 與提升 recall**；AP 幾乎不變（0.9746–0.9785）。
- 因此 **沒有替換基線模型**。`artifacts/` 仍是預設部署候選；其他變體單獨保留，供研究。
- 若未來要利用這批資料，建議：
  1. 用更高門檻（例如 0.95–0.97）或 ensemble；
  2. 只作為 review 優先級，不用於自動回退；
  3. 先人工標註一批 temp/new 的「真破壞 vs 善意回退」，把標籤噪音壓下來；
  4. 用時間加權/使用者分組切分，避免同一破壞者跨 train/test。

## 5. 種子變異與 ensemble

同一份 baseline 資料、同架構，只換隨機種子：

| 模型 | test P | test R | VIP holdout P | ready |
|---|---:|---:|---:|---|
| seed 20261114（`artifacts/`） | 1.0000 | 0.6585 | 1.0000 | true |
| seed 1（`artifacts_seed1/`） | 0.9928 | 0.6675 | 0.9785 | false |
| seed 2（`artifacts_seed2/`） | 0.9872 | 0.5590 | 0.9647 | false |

三個種子的機率平均（未接入 daemon）在共同測試集上：

| 模型 | AP | P@0.85 | R@0.85 | P@0.95 | R@0.95 |
|---|---:|---:|---:|---:|---:|
| 3-seed ensemble | **0.9815** | **1.0000** | **0.7156** | 1.0000 | 0.4980 |
| baseline 單一 seed | 0.9784 | 1.0000 | 0.6831 | 1.0000 | 0.5551 |

結論：baseline 的 1.0 precision 有種子運氣成分；單一模型不應視為穩定的 0.99。3-seed ensemble 在低門檻有更好的 recall，且 precision 仍 1.0。**現已接入 daemon**：部署預設 `kind = "ensemble"`，成員放在 `artifacts/ensemble/`（baseline 仍是 `artifacts/`；`make ensemble` 現以 6 個成員、0.995 安全門檻建置），由 `tools/build_ensemble.py` 產生 `manifest.json` 與 ensemble 門檻。

## 6. Live 3 小時 shadow（trial 關閉、dry_run 仍為 true）

- 833 筆最近更改 → 812 筆候選 → 66 review、2 would-revert、1 alert。
- 兩筆 would-revert：
  - 0.935 `2026年臺北市議員選舉`（臨時帳號的大幅改寫，較可能是善意更新）
  - 0.904 `島田晴香`（加入單曲列表，較可能是善意新增）
- 1 筆 alert：`哥吉拉-0.0` 的劇情改寫被 threat 詞表誤觸（只告警，未回退）。
- 這兩筆都低於 0.95；若把 auto 提高到 0.95，這個窗口會是 0 would-revert，但 recall 會下降。這說明**離線 precision 1.0 不能直接推論上線 precision**；trial/canary 仍是必要。

## 7. IP 使用者（2026-11-14 追加）

使用者要求再把 IP 使用者的被回退編輯加入。檢查結果：

- 35 天內 `mw-reverted` 的 IP 編輯：**0 筆**。
- 抽樣最近 1 天、500 筆 `mw-reverted`：213 筆中 temp=102、registered=111、IP=0。
- 再抽 90 天、2,000 筆 `mw-reverted`：IP 仍然 0。
- 原因：中文維基的匿名編輯已大面積改用 MediaWiki 臨時帳號（`~2026-...`），IP 編輯在最近窗口幾乎不存在。
- VIP 存檔中 IP 提報：52 筆、60 個唯一 diff；48 筆已在 baseline，11 筆不在（多為作者不符），3 筆內容不可得，**新增 0 筆**。
- 因此 `data/dataset_tempnew_ip.jsonl` 與 `data/dataset_tempnew.jsonl` 相同（7,177 筆），沒有再訓練一個「+IP」模型；`data/dataset_ip_only.jsonl` 仍只有 baseline 的 48 筆 IP positives，不足以獨立評估。
- `user_is_ip` / `is_anon` 特徵仍在模型中；IP 使用者的行為實際上已由 1,620 筆臨時帳號樣本覆蓋。

若未來 MediaWiki 改變臨時帳號政策、或需要歷史 IP 資料，應另外建立 IP holdout，而不是把 48 筆舊 VIP 樣本重複加權（會過擬合）。

## 8. 重現

```bash
python -m tools.build_tempnew --days 35 --new-days 30 --new-edits 50 --workers 6
python -m tools.train --data data/dataset_tempnew.jsonl --out artifacts_tempnew \
  --test-after 2026-11-05T00:00:00Z --epochs 14
python -m tools.compare_variants
```
