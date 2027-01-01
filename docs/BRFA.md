# BRFA 申請草稿（中文）

> **使用方式**：把 `[方括號]` 換成你的資料，附上 shadow 模式統計與 diff 抽查結果，貼到 [[Wikipedia:机器人/申请]]。不要直接照抄數字；BAG 會要求你證明這些數字。
>
> 本草稿沒有聲稱已獲批准。未經 BAG 同意與行政員授予 bot flag，請保持 `dry_run=true`。

---

## 申請標題

`[BSROrMaybeBot]：以神經網路輔助回退主命名空間的高信心破壞`

## 1. 基本資料

- **操作者**：[[User:你的用戶名]]
- **機器人帳號**：[[User:BSROrMaybeBot]]
- **申請日期**：[YYYY-MM-DD]
- **運作方式**：全自動（經 BAG 同意的 trial 期間為 canary 限定）
- **原始碼**：[GitHub/GitLab URL]
- **模型/資料說明**：見原始碼 `docs/TRAINING.md`、`docs/DATA.md`

## 2. 任務

監視中文維基百科主命名空間的最近更改，對**高信心**的破壞性編輯執行單筆回退；不回退使用者討論頁、模板、模組、檔案、分類等命名空間；不做封禁、不做保護、不做刪除。

優先處理：

- 明顯的空白化、大量刪除、廣告/垃圾連結、侮辱/攻擊、惡作劇/造假；
- 已知 LTA 的行為模式（僅作為人工複核的優先訊號，不單獨構成回退理由）。

**不處理**：

- 內容爭議、編輯戰、原創研究、引用格式、繁簡轉換；
- 需要 CheckUser/監督的私人資料；
- 死亡威脅、個資、性暴力等敏感內容（只告警，不回退）。

**附帶維護**：自動存檔操作者 [[User talk:溿]] 與本 bot 自己的討論頁的舊月份討論至各自月份存檔頁（需要 bot 帳號的 `skipcaptcha`；已達 ConfirmEdit 的最少編輯次數門檻。溿 的討論頁另受私有濫用過濾器 27 限制，需 bot flag 或 filter 例外；bot 自己的討論頁不受此限制）。

## 3. 技術摘要

- **模型**：字元/詞袋 + 數值特徵的 DAN（deep averaging network），CPU 可執行；輸出經 Platt 校準的破壞機率。
- **訓練資料**：
  - 正樣本：[[WP:VIP]] 存檔中已封禁/鎖定且附 diff 的提報（高精度）＋ `mw-reverted` 標籤編輯（擴增）；
  - 負樣本：存活至少 3 天的隨機主命名空間編輯。
- **時間切分**：test 完全在訓練/校準/門檻選擇之後，避免泄漏。
- **門檻**：在 validation 上選 precision ≥ 0.99 的最低門檻；本模型 strict selection 的 recall 低於 0.10，於 2026-12-23 由操作者手動設為 `ready=true`（`auto=0.95`），並在 trial/canary 下運行；這個 recall 取捨需在 BRFA 中揭露。

### Shadow 結果（請填入實際數字）

| 指標 | 數值 |
|---|---|
| shadow 期間 | [YYYY-MM-DD – YYYY-MM-DD] |
| 處理的最近更改 | [N] |
| 進入 would-revert | [N] |
| 人工抽查 would-revert | [N] |
| 真破壞 | [N] |
| 誤判 | [N] |
| precision | [0.99+] |
| 每日平均 would-revert | [N] |
| 誤判案例 | [diff URL / 簡述] |

### 模型 holdout（`artifacts/metrics.json`）

| 指標 | 數值 |
|---|---|
| test AP | [ ] |
| test ROC-AUC | [ ] |
| precision @ auto | [ ] |
| recall @ auto | [ ] |
| FPR @ auto | [ ] |
| test positives | [ ] |

> 請附上 `metrics.json` 或貼上摘要；BAG 可能會要求可重現的訓練指令。

## 4. 安全機制

1. **`{{bots}}`/`{{nobots}}`**：每次寫入前讀取頁面；命中即跳過。
2. **白名單**：首頁、方針頁、用戶頁、模板、模組、檔案、分類等；可動態新增。
3. **保護頁面**：`sysop`/`interface` 保護直接跳過。
4. **修訂衝突**：寫入前確認 `lastrevid` 仍是候選修訂；用 `baserevid`；衝突即放棄。
5. **單筆回退**：用 `edit` 還原 parent 內容，不用 `rollback`，避免一次回退同用戶多筆編輯。
6. **速率**：`[4]` 次/分、`[40]` 次/小時、`[200]` 次/日；同一用戶/頁面 `[15]` 分鐘冷卻。
7. **trial/canary**：trial 期間只回退 canary 頁面/用戶；每日上限 `[30]`。
8. **STOP**：專案根目錄 `STOP` 檔案可讓 daemon 在 10 秒內停止。
9. **連續錯誤**：`[3]` 次連續失敗自動 `write_paused`，只 review。
10. **敏感內容**：威脅/個資/性暴力只告警，不回退，不把內容貼到公開日誌。
11. **LTA**：只作 review 優先級；命中時要求更高模型分數，不單獨回退。
12. **日誌**：SQLite + JSONL，含 diff URL、分數、理由；保留 `[90]` 天。

## 5. 測試計畫

### 階段 0：shadow（已完成/進行中）

- `dry_run=true`，不回退；
- 每日人工抽查 would-revert；
- 修正誤判、白名單、門檻。

### 階段 1：canary trial（申請 BAG 同意）

- `dry_run=false`、`trial_mode=true`；
- 只回退 `[Wikipedia:沙盒/測試]` 與 `[3–5]` 個低風險條目；
- 每日上限 `[10]`；
- 每日在 BRFA 更新：回退數、誤判數、錯誤、修正。

### 階段 2：擴大 trial

- canary 擴大到 `[20–50]` 個條目/用戶；
- 速率 `[2]`/分、`[20]`/小時；
- 連續 7 天無誤判，且人工抽查 precision ≥ 0.99。

### 階段 3：正式

- BAG 批准、bot flag 授予；
- 速率逐步到 `[4]`/分、`[40]`/小時、`[200]`/日；
- 持續每日 dashboard、每週抽查、每月重訓。

## 6. 申訴與責任

- 申訴管道：[[User talk:BSROrMaybeBot]]、[[User talk:你的用戶名]]、BRFA 頁。
- 操作者承諾在 `[24]` 小時內回應誤判申訴；授權使用者可在討論頁以 `/yes` 標記觸發自動撤銷錯誤回退（仍受頁面最新版本、保護與 `{{bots}}` 檢查）。
- 操作者對機器人的所有編輯負責；若 bot 出錯，操作者負責修復。
- 若 BAG/社群要求，會立即 `touch STOP` 並暫停。

## 7. 宣告

- 本機器人遵守〈[[Wikipedia:機械人方針]]〉、〈[[Wikipedia:回退]]〉、〈[[Wikipedia:破壞]]〉、〈[[Wikipedia:文明]]〉等方針。
- 本機器人不繞過保護、不繞過 `{{bots}}`、不執行未經批准的任務。
- 本機器人的原始碼與模型卡可公開供社群審查。
- 本申請的 trial 範圍與速率以 BAG 的決定為準。

---

## 附：貼文用 wikitext 骨架

```wikitext
== BSROrMaybeBot ==
* '''操作者'''：[[User:你的用戶名]]
* '''機器人帳號'''：[[User:BSROrMaybeBot]]
* '''任務'''：監視主命名空間最近更改，回退高信心破壞；不做封禁/保護/刪除。
* '''運作方式'''：全自動；trial 期間 canary 限定。
* '''原始碼'''：[URL]
* '''模型'''：DAN + Platt 校準；時間切分評估；precision ≥ 0.99 門檻。
* '''Shadow 結果'''：處理 [N] 筆，would-revert [N] 筆，人工抽查 precision [0.99+]。
* '''安全機制'''：{{tl|bots}}、白名單、保護頁跳過、lastrevid/baserevid、單筆回退、速率/冷卻、STOP、敏感內容只告警。
* '''trial 計畫'''：canary [頁面]，每日上限 [10]，每日更新日誌。
* '''申訴'''：[[User talk:BSROrMaybeBot]]。
* ~~~~
```
