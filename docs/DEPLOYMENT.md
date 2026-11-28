# 部署與 BRFA 實務

> 本文件是工程/流程指南，不是法律意見。實際申請請以中文維基百科現行〈[機械人方針](https://zh.wikipedia.org/wiki/Wikipedia:%E6%A9%9F%E6%A2%B0%E4%BA%BA%E6%96%B9%E9%87%9D)〉與 BAG 的指示為準。

## 1. 先決條件

1. **操作者帳號**：有良好編輯紀錄；熟悉反破壞與回退方針。
2. **機器人帳號**：與操作者分開，名稱含 `Bot` 或 `機械人`，例如 `BSROrMaybeBot`。
3. **用戶頁**：標明 `{{bot|操作者}}`、任務、全自動/半自動、運作頻率、速率、緊急停止方式、申訴管道。
4. **BRFA**：在 [[Wikipedia:机器人/申请]] 提出，取得 BAG 同意與測試期；批准後由行政員授予 bot flag。
5. **憑證**：OAuth2（建議）或 bot password；只放在環境變數。
6. **執行環境**：Toolforge、Wikimedia Cloud VPS，或穩定的小型 VPS；CPU 即可。

## 2. 憑證設定

### 2.1 OAuth2（建議）

1. 以機器人帳號登入，前往 `Special:OAuthConsumerRegistration/propose`。
2. 建立 **owner-only** consumer，權限至少：
   - `editpage`（編輯）
   - `read`（讀取）
   - `csrf`（取得 CSRF token）
3. 取得 access token 後：

```bash
export ZWVB_OAUTH_TOKEN='...'
export ZWVB_BOT_NAME='BSROrMaybeBot'
```

設定：

```toml
[auth]
mode = "oauth2"
token_env = "ZWVB_OAUTH_TOKEN"
```

OAuth2 的好處：不用保存密碼、可單獨撤銷、可限制權限。

### 2.2 Bot password

1. `Special:BotPasswords` 建立 bot password，記下 username（`User@BotName`）與 password。
2. 只授予必要權限（`edit`、`read`；若要用 rollback 才加 `rollback`，但本專案不使用 rollback）。

```bash
export ZWVB_BOT_USER='BSROrMaybeBot@deploy'
export ZWVB_BOT_PASS='...'
export ZWVB_BOT_NAME='BSROrMaybeBot'
```

```toml
[auth]
mode = "botpassword"
username_env = "ZWVB_BOT_USER"
password_env = "ZWVB_BOT_PASS"
```

不要把憑證寫進 `config.toml`、shell history、systemd unit 的 `ExecStart` 或 git。用 `EnvironmentFile`（權限 600）或 secret manager。

## 3. 安裝

```bash
git clone <repo> zhwiki-vandal-bot
cd zhwiki-vandal-bot
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp config/example.toml config/config.toml
# 編輯 config.toml：user_agent 改成真实聯絡方式
python -m vandalbot.daemon --config config/config.toml --check
```

`user_agent` 必須包含機器人名稱與可聯絡的 URL/email；Wikimedia 對沒有 UA 的請求會封鎖。

## 4. 影子模式（必要）

維持：

```toml
[policy]
dry_run = true
trial_mode = true
```

執行：

```bash
python -m vandalbot.daemon --config config/config.toml
# 或先跑一次窗口
python -m vandalbot.daemon --config config/config.toml --once 30
```

每天檢查：

- `reports/audit.jsonl` 的 would-revert；
- `reports/review_queue.jsonl`；
- `reports/dashboard.md`；
- `data/state.sqlite3` 的錯誤。

**不要**只看模型分數；要實際點開 diff URL 看變更。記錄誤判原因（善意事實更新、格式修正、內容爭議、LTA 誤配）。

建議至少累積 100 筆人工標註的 would-revert，計算：

```
precision = 真破壞 / (真破壞 + 誤判)
```

未達 `target_precision`（0.99）前，不要進入寫入。

## 5. BRFA 申請

在 [[Wikipedia:机器人/申请]] 建立申請，內容至少包含：

- 機器人帳號、操作者；
- 任務：監視主命名空間最近更改，對高信心破壞回退；
- 全自動/半自動、運作時間、頻率；
- 模型/資料/門檻、precision 估計、shadow 結果；
- 安全機制：`{{bots}}`、白名單、速率、冷卻、修訂衝突、STOP；
- trial 範圍：頁面/用戶數、每日回退上限、canary 清單；
- 日誌與申訴管道；
- 操作者對所有編輯負責的聲明。

`docs/BRFA.md` 有草稿，請替換 placeholder 並附上你的 shadow 數據。

## 6. 受監督 trial

BAG 同意後，才把 `dry_run` 設為 `false`，但保持：

```toml
[policy]
dry_run = false
trial_mode = true
canary_pages = ["Wikipedia:沙盒", "你的測試頁"]
canary_users = []
max_reverts_per_minute = 2
max_reverts_per_hour = 10
max_reverts_per_day = 30
warn = false
```

先只回退 canary 頁面。每天：

- 人工檢查所有回退；
- 檢查是否有 edit conflict/保護頁面錯誤；
- 檢查 `{{bots}}` 是否被遵守；
- 在 BRFA 頁更新日誌/統計。

trial 期間若出現任何誤判：

1. 立即 `touch STOP`；
2. 手動修正；
3. 在 BRFA 說明；
4. 修正模型/白名單/門檻後，經 BAG 同意再恢復。

## 7. 正式運行

BAG 批准、bot flag 授予後，才逐步：

1. `trial_mode=false`；
2. 速率上調到批准值（建議先 4/min、40/hour、200/day）；
3. 視情況開啟 `warn`（只對匿名/臨時帳號，且有冷卻）；
4. 視情況開啟 `report_page`（on-wiki 日誌）。

即使正式運行，也建議：

- 每天看 dashboard；
- 每週人工抽查 20 筆回退；
- 每月重訓/校準；
- 保留 `STOP` 與 `dry_run`。

## 8. systemd 範例

```ini
[Unit]
Description=zhwiki vandal bot
After=network-online.target

[Service]
Type=simple
User=botuser
WorkingDirectory=/srv/zhwiki-vandal-bot
EnvironmentFile=/etc/zhwiki-vandal-bot.env
ExecStart=/srv/zhwiki-vandal-bot/.venv/bin/python -m vandalbot.daemon --config config/config.toml
Restart=on-failure
RestartSec=30
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ReadWritePaths=/srv/zhwiki-vandal-bot/data /srv/zhwiki-vandal-bot/reports /srv/zhwiki-vandal-bot/artifacts
ProtectHome=true

[Install]
WantedBy=multi-user.target
```

`/etc/zhwiki-vandal-bot.env` 權限 600，只放 `ZWVB_*`。

## 9. 監控

- **程序**：systemd `Restart=on-failure`；`journalctl -u zhwiki-vandal-bot`。
- **API**：`maxlag`、429、5xx、`badtoken`；連續錯誤會自動 `write_paused`。
- **行為**：每小時回退數、review 數、precision 抽查、誤判數。
- **模型**：分數分佈、review/revert 比例、ECE；若分數整體漂移，重訓。
- **磁碟**：SQLite/JSONL 大小；日誌輪替。

## 10. 升級與回滾

升級模型：

1. 在 staging 用同一批 recentchanges 比較新舊模型；
2. 更新 `artifacts/`（保留舊版備份）；
3. `--check`；
4. 先 `dry_run=true` 觀察 24 小時；
5. 再切換。

回滾：

```bash
touch STOP
# 還原上一個 artifacts/ 備份
# 或把 dry_run 設回 true
```

## 11. 常見錯誤

| 錯誤 | 原因 | 處理 |
|---|---|---|
| `badtoken` | token 過期/登入失效 | client 會清 token；檢查憑證 |
| `protectedpage` | 頁面保護 | 跳過，不重試 |
| `editconflict` | 頁面已變動 | 放棄，轉 review |
| `maxlag` | 伺服器延遲 | client 自動重試/退避 |
| `assert=user` 失敗 | OAuth/bot password 無效 | 重新授權 |
| `permissiondenied` | 帳號無 edit 權限 | 檢查 bot flag/block |
| 429 | 請求過快 | 提高 `min_interval`、降低 workers |

## 12. 退役

1. `touch STOP`，停止 daemon；
2. 在 BRFA/用戶頁公告；
3. 撤銷 OAuth/bot password；
4. 請行政員移除 bot flag；
5. 保留/歸檔日誌（依隱私政策）。
