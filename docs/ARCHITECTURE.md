# 架構與設計決策

## 1. 目標與非目標

**目標**

- 在不佔用 GPU 的前提下，對中文維基百科的主命名空間編輯給出**可校準的破壞機率**。
- 把「評分」與「寫入」徹底分開：模型只輸出分數，安全層決定是否行動。
- 預設可唯讀跑完整條流水線，讓社群在批准前看到真實的 would-revert 清單。
- 每一個自動行動都有結構化審計紀錄，且可被單一開關停止。

**非目標**

- 不是 CheckUser、不是管理員、不做封禁。
- 不處理私人資料、不繞過保護、不繞過 `{{bots}}`。
- 不追求「回退所有破壞」；追求**高 precision 的低爭議回退**。

## 2. 資料流

```
recentchanges (rcprop=ids|title|user|timestamp|comment|sizes|tags|flags)
  → 基本過濾（ns、bot、counter-vandalism tags、revert summary、已見 revid）
  → 批次 get_revisions(current + parent, rvslots=main)
  → extract_diff（共同前後綴修剪 → 行級 diff → 小區塊字元級細化）
  → build_feature_bundle
       ├─ token bags: added / removed / meta(comment+title)
       ├─ numeric features: 48 維（長度、比例、匿名、tag、時間、規則訊號）
       └─ LTA match: 只用於 review 優先級與 margin
  → DAN forward → logit → Platt calibration → score
  → DecisionEngine（safeguards）
  → Executor（dry-run / revert / warn / alert）
  → SQLite + audit.jsonl + review_queue.jsonl + dashboard.md
```

## 3. 模型

### 3.1 輸入

- **added bag**：新增文字的字元、ASCII 詞、CJK bigram，最多 220 token。
- **removed bag**：刪除文字，最多 220 token。
- **meta bag**：編輯摘要＋頁面標題，最多 64 token。
- **numeric**：48 維，見 `vandalbot/features.py::NUMERIC_FEATURES`。

分開 added/removed 是刻意的：大量刪除（blanking）與大量插入（spam/hoax）的訊號方向不同；共用一個 bag 會把兩者平均掉。

### 3.2 網路

```
ha = mean(E[xa]); hr = mean(E[xr]); hm = mean(E[xm])
hn = ReLU(xn Wn + bn)
h  = [ha; hr; hm; hn]
z1 = ReLU(h W1 + b1); z1 = dropout(z1)
z2 = ReLU(z1 W2 + b2); z2 = dropout(z2)
p  = sigmoid(z2 W3 + b3)
```

- `d=64`, `hidden_num=32`, `hidden1=128`, `hidden2=64`。
- 手寫反向傳播；`np.bincount` 做 embedding scatter-add，避免 `np.add.at` 的效能問題。
- `tests/test_model.py` 用數值梯度檢查 `W3`、`b1`、`Wn`。

### 3.3 校準與門檻

- 在 validation 上 fit Platt scaling：`p = sigmoid(a·logit + b)`。
- 門檻不是拍腦袋的 0.5：在 validation 上選**最低**能達到 `target_precision`（預設 0.99）且 recall ≥ `min_recall` 的門檻。
- `ready` 需同時滿足：validation 選得出門檻、test precision ≥ target、test recall ≥ min_recall、test positives ≥ 20。
- 若 `ready=false`，`DecisionEngine` 一律把高分編輯送 review，除非設定 `allow_unready_model=true`（只建議在受監督實驗中使用）。

## 4. 安全閘門

`DecisionEngine` 的順序是刻意的：先排除「根本不該碰」的編輯，再談分數。

| 順序 | 閘門 | 結果 |
|---|---|---|
| 1 | `enabled=false` / 命名空間不符 | skip |
| 2 | bot 編輯、自己、counter-vandalism tag、revert summary | skip |
| 2a | `trusted_groups`（預設 `bot`、`extendedconfirmed`） | skip |
| 2b | 群組查詢失敗（`groups_known=false`） | review |
| 3 | 頁面/用戶白名單、report page | skip |
| 4 | 變更太小（< 3 chars） | skip |
| 5 | 新頁面（無 parent 可還原） | review |
| 6 | `{{nobots}}` / `{{bots|deny=...}}` | skip |
| 7 | `sysop`/`interface` 保護 | skip |
| 8 | 威脅內容 | alert（不自動回退） |
| 9 | 變更太大（> 50 KB） | review |
| 10 | 模型未 ready | review |
| 11 | 分數 < review | skip |
| 12 | 分數 < auto | review |
| 13 | LTA 命中但分數未超過 `auto + margin` | review |
| 14 | trial mode 且非 canary | review |
| 15 | 速率/用户/頁面冷卻 | review |
| 16 | `dry_run` | 記錄 would-revert |
| 17 | 全部通過 | 寫入 |

### 4.1 寫入前的二次檢查

`Executor._revert()` 不信任 recentchanges 的快照：

1. 重新讀取頁面，確認 `lastrevid == candidate.revid`；否則放棄（頁面已前進）。
2. 重新檢查頁面保護與 `{{bots}}`。
3. 取得 parent revision 的完整內容；若被刪除/隱藏則放棄。
4. 用 `action=edit` + `baserevid` 還原 parent 內容（**不用 `rollback`**，避免一次回退同用戶的多筆編輯）。
5. 若 `editconflict`/`protectedpage`/`pagedeleted`，記錄並轉 review，不重試。

### 4.2 為什麼不用 `action=rollback`

`rollback` 會回退「該用戶自上次其他編者編輯以來」的所有編輯，可能包含善意的中間編輯。逐筆 `edit` + `baserevid` 只還原一筆，且用修訂 ID 防止競態。

## 5. LTA 觀察名單

- 規則在 `config/lta_rules.toml`，人工整理，窄範圍。
- 命中 username/summary/IP CIDR 才算 match；**只有 title 命中不算 match**，只算 `target_hit`。
- LTA match 不降低自動回退門檻；相反地，要求在 `auto + lta_score_margin` 以上，否則轉 review。
- 理由：破壞者名稱/摘要可被模仿；對新用戶的假陽性成本高於延遲一筆真陽性。

## 6. 狀態與審計

- SQLite `seen`：避免重複處理同一 revid。
- SQLite `actions`：每一筆 review/revert/alert，含 dry_run 旗標。
- `reports/audit.jsonl`：逐筆決策、分數、理由、diff URL、變更摘要（截斷）。
- `reports/review_queue.jsonl`：待人工複核隊列。
- `reports/dashboard.md`：最近行動、模型 holdout 指標、錯誤。
- `STOP`：專案根目錄的檔案；daemon 每個迴圈檢查，存在即退出。

## 7. 失敗模式

| 失敗 | 偵測 | 反應 |
|---|---|---|
| API 連續錯誤 | `max_consecutive_errors` | `write_paused=true`，只 review，告警 |
| 模型檔案損壞 | `--check` / `load_runtime` | 啟動失敗，不執行 |
| 門檻檔缺失 | `Thresholds.load` 預設 `ready=false` | 全部 review |
| 憑證失效 | `WikiError(code=auth/badtoken)` | 停止寫入，記錄 |
| 頁面快速變動 | `lastrevid != candidate.revid` | 放棄，轉 review |
| 誤判 | 人工回退/申訴 | 加入負樣本、白名單、調整門檻 |

## 8. 為什麼是 NumPy 而不是 PyTorch

- 目標環境是小型 VPS/Toolforge，CPU-only、無 GPU。
- 模型小（約 2–3M 參數），NumPy 足夠；也讓依賴與部署更簡單。
- 推論與訓練共用同一份 forward/backward，梯度檢查可在 CI 跑。
- 若日後要換成 transformer，`vandalbot/model.py` 的介面（`predict_logits`/`save`/`load`）不變，daemon 不需改。
