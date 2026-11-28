# 安全論證與失效處理

## 1. 威脅模型

| 風險 | 例子 | 緩解 |
|---|---|---|
| 假陽性 | 把善意的事實更新/格式修正判成破壞 | 高門檻、trial、canary、人工複核隊列、白名單、LTA margin |
| 假陰性 | 漏掉細緻的 POV/原創研究 | 不承諾全覆蓋；shadow 指標透明；人工巡邏仍存在 |
| 標籤偏差 | `mw-reverted` 把內容爭議當破壞 | VIP 高權重、分開評估、人工抽查 |
| 模型漂移 | 新破壞模式、新界面、新帳號命名 | 定期重訓、dashboard、review 率監控 |
| 憑證洩漏 | bot password/OAuth token 外洩 | 只從環境變數讀取、最小權限、OAuth2 優先、可撤銷 |
| 競態 | 回退時頁面已被其他編者修改 | `lastrevid` 檢查 + `baserevid` + 衝突即放棄 |
| 編輯戰 | 回退一個正在被討論的編輯 | revert summary 過濾、同頁/同用戶冷卻、每日上限 |
| 敏感內容 | 死亡威脅、個資、性暴力 | 只告警，不自動回退、不把內容貼到公開頁 |
| 輿論/騷擾 | 破壞者故意引誘 bot 回退以製造話題 | RBI 原則、低調日誌、不回應挑釁、必要時暫停 |
| 供應鏈 | 依賴套件被入侵 | 固定依賴、最小套件、部署前 `pip freeze`/hash 檢查 |

## 2. 縱深防禦

1. **設定層**：`dry_run=true`、`trial_mode=true`、`allow_unready_model=false`、`enabled=true`。
2. **模型層**：`ready` 檢查；未達 precision 目標不自動回退。
3. **決策層**：16 道閘門（見 ARCHITECTURE）。
4. **執行層**：寫入前重讀頁面、保護/`{{bots}}` 檢查、`baserevid`。
5. **速率層**：每分鐘/小時/日、每用戶/頁面冷卻。
6. **故障層**：連續錯誤自動 `write_paused`；`STOP` 檔案；SIGINT/SIGTERM。
7. **審計層**：SQLite + JSONL；每一筆都有 diff URL、分數、理由。
8. **社群層**：BRFA、trial、公開日誌、申訴管道、操作者負責。

## 3. 不可妥協的規則

- 不在未經 BRFA 批准的情況下開啟 `dry_run=false`。
- 不繞過 `{{nobots}}`/`{{bots|deny=...}}`。
- 不回退 `bot` 或 `extendedconfirmed` 群組；群組查詢失敗時轉 review，不猜測。
- 不對 `sysop`/`interface` 保護頁面嘗試寫入。
- 不自動回退明顯的威脅/個資/性暴力內容；只告警。
- 不用 `rollback` 一次回退多筆編輯。
- 不在同一頁面/同一用戶冷卻期內重複回退。
- 不把 OAuth token、bot password、cookie 寫進設定檔、日誌或 git。
- 不把被隱藏/監督的修訂內容寫進日誌。

## 4. 誤判處理 SOP

1. 任何人可在機器人用戶討論頁或操作者討論頁提出申訴。
2. 操作者在 24 小時內回退該筆自動回退（或請管理員協助）。
3. 將該 diff 加入 `data/false_positives.jsonl`（格式同 dataset，label=0，source=`appeal`），並在下次重訓時加入負樣本。
4. 若同一頁面/主題在 7 天內出現 2 次以上誤判，加入 `whitelist_pages`。
5. 若同一用戶被誤判，加入 `whitelist_users` 並檢查是否有名稱/IP 與 LTA 規則過度匹配。
6. 在 dashboard/日誌記錄事件與修正。

## 5. 停止開關

### 5.1 立即停止

```bash
touch STOP
```

daemon 在下一個迴圈（最多 10 秒）看到檔案就退出。若 daemon 正在寫入，會先完成當前 API 呼叫；不會中斷已送出的 edit。

### 5.2 只停止寫入、保留評分

把 `config.toml` 的 `dry_run` 改回 `true`，重啟 daemon。或把 `enabled=false` 完全停止。

### 5.3 撤銷權限

- OAuth2：在 `Special:OAuthManageMyGrants` 撤銷 grant。
- Bot password：在 `Special:BotPasswords` 刪除。
- Bot flag：請行政員/監管員移除。

## 6. 日誌與隱私

- `audit.jsonl` 只存 diff 的**截斷純文字**（240 字），不存完整頁面。
- 威脅/個資案例只存標題、revid、分數、理由，不存具體內容。
- 日誌保留 90 天後可壓縮/刪除；SQLite 可定期 vacuum。
- 若日誌要公開，先人工檢查是否包含個資或誹謗內容。

## 7. 已知限制

- 這不是一個「證明安全」的系統；它是一個**降低風險**的系統。社群仍需人工巡邏。
- 模型是從維基百科資料學來的，會繼承資料中的偏差（例如對匿名/臨時帳號的過度依賴）。
- LTA 規則可能過度匹配名稱相似的新用戶；因此只作 review 訊號。
- 中文繁簡/地區詞、長篇語意破壞、引用造假，仍是弱點。
- 對抗性攻擊：破壞者可以模仿善意摘要、使用與 LTA 無關的新帳號；模型無法保證識別。

## 8. 安全檢查清單（部署前）

- [ ] `python -m vandalbot.daemon --check` 通過
- [ ] `dry_run=true` 跑過至少 7 天
- [ ] 人工抽查 100 筆 would-revert，precision ≥ 0.99
- [ ] `trial_mode=true`，canary 頁面/用戶已設定
- [ ] `STOP` 開關測試過
- [ ] 速率限制與冷卻測試過
- [ ] `{{nobots}}`/保護頁面測試過
- [ ] 申訴管道與操作者聯絡方式已寫在用戶頁
- [ ] BRFA 已批准，trial 範圍與速率已公告
- [ ] 日誌備份/輪替已設定


## Shadow sus page

`policy.sus_page_enabled=true` 時，review / dry-run revert 會 append 到
`policy.sus_page`（預設 `User:BSROrMaybeBot/sus`）。

此頁必須先由人建立：bot 目前沒有 `createpage` 權限，建立失敗會記在
`store.errors`，不會影響 article dry-run。
