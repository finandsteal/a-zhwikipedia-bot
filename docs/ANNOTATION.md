# 快速人工標註程式

一個本機網頁 UI，專門用來看 diff、按快捷鍵標註「破壞 / 善意 / 跳過」。不需要安裝 Flask、資料庫服務或前端 build step，只用 Python 標準庫 + 原生 JS。

## 啟動

```bash
cd zhwiki-vandal-bot
python -m tools.annotate --data data/dataset.jsonl --port 8765
```

打開 `http://127.0.0.1:8765/`。

建議先用小一點的佇列：

```bash
# live review queue（daemon 持續寫入；新的記錄會含 diff 文字與分數）
python -m tools.annotate --data reports/review_queue.jsonl --port 8765
```

或只取前 200 筆、隨機排序：

```bash
python -m tools.annotate --data data/dataset.jsonl --limit 200 --shuffle
```

## 快捷鍵

| 鍵 | 動作 |
|---|---|
| `1` / `A` | 標為 **破壞**（bad） |
| `2` / `D` | 標為 **善意**（good） |
| `S` / `Space` | 跳過（skip） |
| `U` | 復原上一筆 |
| `←` / `→` | 上一筆 / 下一筆（不標註） |
| `Enter`（在備註框）| 直接標為破壞 |
| `Esc` | 離開備註框 |

標註後會自動跳到下一筆；接近佇列尾端時會自動載入下一批。右上角可切換「未標註 / 全部 / 已標破壞 / 已標善意 / 已跳過」，也可以搜尋標題、用戶、摘要。

## 資料格式

每一行 JSON（JSONL），至少要有：

```json
{"revid": 123, "title": "條目", "user": "~2026-...", "timestamp": "...",
 "comment": "...", "added": "...", "removed": "...", "parentid": 122,
 "added_chars": 10, "removed_chars": 3, "source": "reverted"}
```

`score` 可選；有分數時會顯示在標題旁。`data/dataset.jsonl`、`reports/review_queue.jsonl`、`reports/bench_audit.jsonl` 都符合（audit 沒有 `added_chars` 也可以）。新的 `reports/review_queue.jsonl` 記錄已含 `added` / `removed` / `comment` 等欄位；舊版本留下的記錄可能只有連結與分數。

UI 會偵測檔案變更並自動重載新加入的 review 項目；若檔案尚不存在，會先以空佇列啟動，等 daemon 寫入後再載入。

## 標籤存哪裡

- SQLite：`data/annotations.sqlite3`（預設）
- 每次按鍵即時寫入，重新啟動不會丟失
- 可用 `--db` 指定其他位置

匯出：

```bash
# 從 UI 右上角「匯出 JSONL」，或：
python -m tools.annotate --db data/annotations.sqlite3 --export data/human_labels.jsonl
```

匯出欄位：`revid, label, note, source, annotator, title, user, timestamp, updated_at`。

## 把人工標籤套回訓練資料

```bash
python -m tools.apply_annotations \
  --data data/dataset.jsonl \
  --labels data/human_labels.jsonl \
  --out data/dataset_human.jsonl
```

規則：

- `bad` → `label=1`、`weight=3.0`、`source=human:bad`
- `good` → `label=0`、`weight=3.0`、`source=human:good`
- `skip` → 丟棄（不確定，不拿來訓練）
- 未標註 → 保留原本標籤

之後可訓練：

```bash
python -m tools.train --data data/dataset_human.jsonl \
  --out artifacts_human --test-after 2026-11-05T00:00:00Z
```

## 為什麼這樣比較快

- 一頁一筆，diff 左右並排，新增/刪除分色
- 不需要開維基頁面；標題可直接點到 diff
- 快捷鍵 + 自動前進 + 批次預載
- 標籤即時寫入 SQLite，不會因關頁丢失
- 可切換「未標註」專心清隊列，也可回頭改已標項目

## 注意

- 本機模式預設只綁 `127.0.0.1`，不要直接暴露到公網；公開實例必須以 `--auth oauth` 啟動並設好 OAuth 環境變數，否則 `run-web.sh` 會 fail-closed。
- `added`/`removed` 已經過 `strip_wiki_markup` 簡化；真正判斷請點 diff 連結看原始版本。
- 標註是主觀判斷；建議同一批由兩人交叉檢查，或至少每 20 筆抽 1 筆複核。
- 不要把含個資/誹謗的 diff 截圖或公開；本工具只存在本機 SQLite。

## Toolforge 公開實例與受信任使用者

專案在 Toolforge 有一個持續運行的實例：

```
https://<tool>.toolforge.org/
```

- 使用 MediaWiki OAuth 2.0 登入（授權碼流程 + PKCE）。登入後讀取 `oauth2/resource/profile` 的 `groups`，只允許 `allowed_groups`（預設 extendedconfirmed、sysop）；`blocked` 帳號會被拒絕。
- 必要環境變數：`ANNOTATOR_OAUTH_CLIENT_ID`、`ANNOTATOR_OAUTH_CLIENT_SECRET`、`ANNOTATOR_OAUTH_REDIRECT_URI`。選用：`ANNOTATOR_ALLOWED_GROUPS`、`ANNOTATOR_SESSION_SECRET`、`ANNOTATOR_SESSION_TTL`。
- OAuth consumer 在 <https://meta.wikimedia.org/wiki/Special:OAuthConsumerRegistration/propose> 建立；Consumer version 選 `OAuth 2.0`，Callback URL 必須與 `ANNOTATOR_OAUTH_REDIRECT_URI` 完全一致（例如 `https://zhwiki-vandal-bot.toolforge.org/oauth/callback`），只申請「User identity verification only」即可。
- 登入狀態以 HMAC 簽章的 HttpOnly／SameSite cookie 維持，預設 12 小時；伺服器不保存 access token。
- 標註者帳號會寫入 `labels.annotator`；匯出 JSONL 也包含 `annotator`。舊資料庫會自動新增該欄位，既有列的 `annotator` 為空。
- 使用者可在 <https://meta.wikimedia.org/wiki/Special:OAuthManageMyGrants> 撤銷授權；操作者可在 Toolforge 更換 OAuth consumer 憑證。
- 介面預設淺色，右上角可切換淺色／深色；偏好存在瀏覽器的 `localStorage`，不會送到伺服器。
- 右上角可切換「原文／簡體／繁體」顯示；伺服器用內建 OpenCC `t2s`／`s2t` 轉換目前顯示的 diff 文字，不改原始資料、標註或匯出。
- 公開實例的 queue 是 daemon 寫入的 `reports/review_queue.jsonl`，標註存 `data/annotations.sqlite3`；標籤會用於日後訓練，但目前不會自動套回模型，需人工匯出／套用。

### 社群公告草稿（可直接使用）

> **標題：BSROrMaybeBot 人工標註工具（實驗中）— 邀請巡查者協助**
>
> 各位好，我是 [[User:溿|溿]]。我目前正在試行反破壞機器人 **BSROrMaybeBot**，想建立一個小型人工標註佇列，累積「破壞／善意」的判斷，作為日後改進模型的資料。
>
> 工具網址：https://zhwiki-vandal-bot.toolforge.org/（以 MediaWiki 帳號登入；系統只允許 extendedconfirmed 或管理員（sysop）。）
>
> **它做什麼**
> - 逐筆顯示機器人捕獲的修訂 diff：新增／刪除內容、編輯摘要與模型分數
> - 按 `1` 標為破壞、`2` 標為善意、`S` 跳過；標記即時存檔，可返回修改
> - 只查看公開修訂的公開內容；標註**不會編輯任何維基頁面**，只記錄在 Toolforge 的資料庫
> - 標註會記下你的使用者名稱，方便日後追溯與覆核
>
> **誰可以使用**
> - 只要符合 **extendedconfirmed 或管理員（sysop）**，直接開網址以 MediaWiki 帳號登入即可，不需要另外申請密碼
> - 若系統顯示權限不足，請確認你的帳號群組
>
> **請注意**
> - 這是實驗工具，標註屬於主觀判斷；請點 diff 連結查看原始內容，不要只看工具內已簡化的文字
> - 標籤會用於日後模型訓練；**目前不會即時改變機器人的回退判斷**
> - 機器人仍在 trial／canary 階段；日常誤報仍歡迎用 [[User talk:BSROrMaybeBot]] 的 `/yes`、`/no` 機制回報
