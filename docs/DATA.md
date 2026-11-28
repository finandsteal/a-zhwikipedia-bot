# 資料卡（Data Card）

## 1. 來源

| 來源 | 用途 | 取得方式 | 授權 |
|---|---|---|---|
| 中文維基百科 [[WP:VIP]] 月存檔 | 高精度正樣本 | `action=parse` 取得 wikitext | CC BY-SA 4.0 |
| 中文維基百科 `mw-reverted` 最近更改 | 擴增正樣本 | `list=recentchanges&rctag=mw-reverted` | CC BY-SA 4.0 |
| 中文維基百科一般最近更改 | 負樣本 | `list=recentchanges` | CC BY-SA 4.0 |
| 修訂內容與 diff | 特徵 | `prop=revisions&rvslots=main`、本地 diff | CC BY-SA 4.0 |

- 收集時間：2026-11（實際以 `data/dataset.jsonl` 的 timestamp 為準）。
- 收集者：本專案的操作者/研究者。
- 不含 CheckUser、監督、私人日誌、非公開資料。

## 2. 標籤定義

- `label=1, source=vip`：VIP 存檔中「已封禁/已鎖定」且附 diff，且 diff 作者與提報用戶/IP 範圍相符。
- `label=1, source=reverted`：修訂帶 `mw-reverted` 標籤（曾被回退）。
- `label=0, source=random`：主命名空間、非 bot、非反破壞標籤、摘要非回退、存活至少 3 天的隨機編輯。
- `weight`：VIP 2.0、reverted 1.0、random 1.0；訓練時再乘類別權重。

### 已知偏差

1. **`mw-reverted` 不是「破壞」的黃金標準**：包含內容爭議、善意回退、回退後恢復。
2. **VIP 檢舉可能有爭議**：只取有封禁/鎖定處置者，但仍可能有用戶爭議。
3. **負樣本含未發現的破壞**：存活 3 天不代表善意。
4. **匿名/臨時帳號比例高**：模型可能學到「匿名＝破壞」的捷徑；數值特徵有 `is_anon`/`is_temp`，需在評估中檢查。
5. **時間/主題偏差**：35 天窗口、以中文維基為主；不保證跨語言/跨時期。
6. **長尾與新詞**：字元詞彙表對新網路用語、特定 LTA 新花樣可能 OOV。
7. **被刪除/隱藏修訂**：內容不可得，資料集會跳過，可能低估某些破壞。

## 3. 規模（訓練後填入）

| 項目 | 數量 |
|---|---|
| 總 rows | 4,890 |
| positives | 2,400 |
| negatives | 2,490 |
| VIP positives | 656 |
| reverted positives | 1,744 |
| train / val / test | 3,091 / 545 / 1,125 |
| vocab size | 20,108 |
| 平均 diff 字元數 | 993（新增 640 / 刪除 353） |

## 4. 前處理

- `extract_diff`：共同前後綴修剪 → 行級 `SequenceMatcher` → 小區塊字元級細化；每邊截斷至 900 字元（保留頭尾）。
- `tokenize`：NFKC、去零寬、URL/email 佔位、CJK 單字 + bigram、ASCII 詞/數字/標點。
- 數值特徵標準化：只用 train 的 mean/std，clip 到 [-8, 8]。
- 不儲存完整頁面內容；只存 diff 的截斷片段。

## 5. 隱私與安全

- 資料來自公開修訂；但仍可能包含個資、誹謗、威脅。`audit.jsonl` 只存截斷純文字；敏感內容只告警、不轉貼。
- 若資料集要公開，請先人工掃描是否含個資/未成年人/暴力內容，必要時刪除或遮蔽。
- 不使用非公開日誌、CheckUser 結果、watchlist 或私人通訊。

## 6. 建議用途

- 訓練/評估反破壞 ranking 模型；
- 研究標籤偏差、校準、precision-recall 權衡；
- 作為更大型模型（transformer）的 baseline。

## 7. 不建議用途

- 直接作為「誰是破壞者」的判決；
- 對特定用戶/IP 做畫像或追蹤；
- 未經社群審查的自動封禁/回退；
- 跨語言直接套用（需重新評估）。

## 8. 維護

- 每次重訓更新本資料卡的規模與時間。
- 記錄標籤規則變更（例如新增 negative 過濾）。
- 保留 `data/dataset.jsonl` 的 hash 與 `artifacts/metrics.json`，以便重現。
