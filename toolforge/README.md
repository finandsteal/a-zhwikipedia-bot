# Toolforge 部署（GBDT 版）

重點：**預設 `dry_run=true`，未經 BRFA 不寫入維基**。GBDT 是預設模型，需要 `scikit-learn`。

## 0. 環境需求

- Toolforge tool account（例如 `zhwiki-vandal-bot`）
- 專案放在 `/data/project/zhwiki-vandal-bot`
- 四個 job：`vandal-bot`（continuous worker）、`annotator`（公開網頁，MediaWiki OAuth 登入）、`monthly-retrain`（每月回饋重訓）、`candidate-evaluator`（每日 live A/B 候選評估）
- envvars：`ZWVB_BOT_NAME`、`ZWVB_OAUTH_TOKEN`、`ANNOTATOR_OAUTH_CLIENT_ID`、`ANNOTATOR_OAUTH_CLIENT_SECRET`、`ANNOTATOR_OAUTH_REDIRECT_URI`

## 1. 上傳程式

```bash
ssh login.toolforge.org
become zhwiki-vandal-bot
cd "$HOME"

# 方式 A：git
git clone <your-repo-url> zhwiki-vandal-bot

# 方式 B：從本機打包上傳
scp dist/zhwiki-vandal-bot-0.1.0.tar.gz <user>@login.toolforge.org:/tmp/
tar xzf /tmp/zhwiki-vandal-bot-0.1.0.tar.gz -C "$HOME"
```

> 打包檔已含 `artifacts_gbdt/model.joblib`、`thresholds.json`、`config/config.toml`。  
> 不需要 `data/sections.jsonl` 才能**執行**，只有重訓時才需要。

## 2. 安裝

```bash
cd "$HOME/zhwiki-vandal-bot"
bash toolforge/setup.sh
```

會建 `venv/`、安裝 `requirements.txt`（含 scikit-learn）、建立 `data/`、`reports/`，並跑 `--check`。  
預期看到 `OK: config and model artifacts look usable`，並確認 `kind = "gbdt"`。

## 3. 設定

編輯 `config/config.toml`：

```toml
[wiki]
user_agent = "BSROrMaybeBot/0.1 (https://zh.wikipedia.org/wiki/User:BSROrMaybeBot; contact: ...) python-requests"

[auth]
mode = "oauth2"        # 或 "botpassword"

[model]
kind = "gbdt"          # 預設
gbdt_dir = "artifacts_gbdt"

[policy]
dry_run = true         # BRFA 批准前保持
trial_mode = true
trusted_groups = ["bot", "extendedconfirmed", "autoreviewer", "patroller", "rollbacker", "sysop"]
run_page = "User:BSROrMaybeBot/Run"
```

先手動建立 `User:BSROrMaybeBot/sus`（空白或放一段 header 即可）。`BSROrMaybeBot` 目前只有 `*, user` 群組，沒有 `createpage`，所以 bot **不能自己建立**這個頁面；頁面存在後才能 append。

`policy.revert_method = "undo"` 是預設：使用 `action=edit` + `baserevid` 精準還原，只需要 bot 的 `edit` 權限。若帳號之後取得 `rollback` 權限，可改成 `"rollback"`。

`run_page` 內容是 `False`/`0`/`no`/`off` 時，daemon 會在 ~10 個 poll 內停止。

## 4. 環境變數

```bash
toolforge envvars create ZWVB_BOT_NAME BSROrMaybeBot
toolforge envvars create ZWVB_OAUTH_TOKEN
toolforge envvars create ANNOTATOR_OAUTH_CLIENT_ID
toolforge envvars create ANNOTATOR_OAUTH_CLIENT_SECRET
toolforge envvars create ANNOTATOR_OAUTH_REDIRECT_URI https://<tool>.toolforge.org/oauth/callback
toolforge envvars list
```

不要用 `botpassword` 又把密碼寫進 shell history；可用 `auth.token_env` 指定環境變數名稱。

## 5. 啟動前自檢

先確認 token 是哪個帳號：

```bash
ZWVB_OAUTH_TOKEN='...' python -m tools.check_oauth --config config/config.toml
```

輸出的 `user` 必須是 **bot 帳號**（例如 `BSROrMaybeBot`），不是你的個人帳號。`rollback right` 必須是 `True`。


```bash
venv/bin/python -m vandalbot.daemon --config config/config.toml --check
venv/bin/python -m vandalbot.daemon --config config/config.toml --once 5
```

`--once` 只讀取最近更改、評分、寫 review，不寫維基。

## 6. 載入 jobs

```bash
bash toolforge/start.sh
toolforge jobs list
toolforge jobs logs vandal-bot
```

`jobs.yaml` 的路徑固定為 `/data/project/zhwiki-vandal-bot`；tool 名稱不同就要全域替換。

`annotator` 只在設定 OAuth 環境變數（`ANNOTATOR_OAUTH_CLIENT_ID`、`ANNOTATOR_OAUTH_CLIENT_SECRET`、`ANNOTATOR_OAUTH_REDIRECT_URI`）才啟動，否則 `run-web.sh` 會直接失敗（刻意的 fail-closed）。

`monthly-retrain` 每月（`@monthly`）執行 `toolforge/run-retrain.sh`，
會從 `User talk:BSROrMaybeBot` 收集 extendedconfirmed 使用者的
`template:yes` / `template:no` 誤判標記，以 production split 重訓 6 成員 ensemble。
回饋只用於 train；validation/test 固定使用 `val_prod` / `test_prod`，候選沿用目前部署的
`auto` threshold。只在通過 validation AP 提升與 test 不退步檢查時替換
`artifacts/ensemble/`；daemon 會自動熱載入。
設定在 `config/config.toml` 的 `[feedback]`。
月份資料按 `tagged_at` 分組，只有讓 probe 模型 validation AP 提升的月份才會進入
`data/feedback/` 並用於訓練；未提升的月份會放到 `data/feedback_rejected/`。

通過離線門檻的候選會先放到 `artifacts/.ensemble_candidate/`，由 daemon 自動切換成 shadow
模型；daily `candidate-evaluator`（或下一次 monthly run）的 live A/B 通過後才替換
`artifacts/ensemble/`。

重訓需要 `data/splits_ctx_big/{train,val_prod,test_prod}.jsonl`；這些檔案未追蹤在 git，
首次部署或重建資料時要另外上傳：

```bash
# 本機
tar -C data -czf /tmp/splits_ctx_big.tar.gz splits_ctx_big
scp /tmp/splits_ctx_big.tar.gz <user>@login.toolforge.org:/tmp/
# Toolforge（become <tool> 後）
tar -C /data/project/<tool>/app/data -xzf /tmp/splits_ctx_big.tar.gz
```

Live shadow A/B 目前用 `artifacts/ensemble_previous` 作舊 production baseline（commit
`e1b27ec`）。本機先產生並上傳：

```bash
python -m tools.materialize_old_ensemble --commit e1b27ec --out artifacts/ensemble_previous
tar -C artifacts -czf /tmp/ensemble_previous.tar.gz ensemble_previous
scp /tmp/ensemble_previous.tar.gz <user>@login.toolforge.org:/tmp/
# Toolforge（become <tool> 後）
tar -C /data/project/<tool>/app/artifacts -xzf /tmp/ensemble_previous.tar.gz
```

`[ab_test]` 只會讓舊模型 shadow 評分並寫入 `reports/ab_shadow.jsonl`，不會改變現行動作。

`candidate-evaluator` 每日執行 `toolforge/run-candidate-eval.sh`，也就是
`monthly_retrain --candidate-only`：只評估 `artifacts/.ensemble_candidate/`，不會重新訓練。
達到觀察期與 live 樣本門檻後，通過就替換 `artifacts/ensemble/`，失敗就刪除候選。

切換 trial mode（會修改 `config/config.toml` 並重啟 `vandal-bot`）：

```bash
bash toolforge/trial-mode.sh off   # 關閉 trial_mode，開始對一般條目運作
bash toolforge/trial-mode.sh on    # 恢復 trial_mode（只動 canary 頁面）
```

啟動／停止所有 jobs（`vandal-bot`、`annotator`、`monthly-retrain`、`candidate-evaluator`）：

```bash
bash toolforge/start.sh   # 依 jobs.yaml 建立/更新 jobs，並列出狀態
bash toolforge/end.sh     # 刪除四個 jobs（也會移除 annotator 的公開網址）
```

`end.sh` 是刪除 job 而非暫停；之後用 `start.sh` 會依 `jobs.yaml` 重新建立。

## 7. 標註 UI

```
https://<tool>.toolforge.org/
```

- MediaWiki OAuth 登入：只允許 `ANNOTATOR_ALLOWED_GROUPS`（預設 `extendedconfirmed,sysop`）中的使用者
- 預設 queue：`reports/review_queue.jsonl`（daemon 持續寫入，UI 會自動重載）
- 標註存 `data/annotations.sqlite3`
- 匯出：UI 右上角，或 `venv/bin/python -m tools.annotate --export data/human_labels.jsonl`

**建立 OAuth consumer**：

1. 以操作者帳號登入，前往 <https://meta.wikimedia.org/wiki/Special:OAuthConsumerRegistration/propose>。
2. **Consumer version** 選 `OAuth 2.0`；**Callback URL** 填 `https://<tool>.toolforge.org/oauth/callback`，必須和 `ANNOTATOR_OAUTH_REDIRECT_URI` 完全一致。
3. **Applicable project** 選 `zh.wikipedia.org`；權限選 **User identity verification only** 即可（只需要 username 與 groups）。
4. 送出後把 Client ID / Client secret 設成 `ANNOTATOR_OAUTH_CLIENT_ID`、`ANNOTATOR_OAUTH_CLIENT_SECRET`。

**存取與署名**：登入後系統讀取 OAuth profile 的 `groups`，只允許 extendedconfirmed／sysop，被封鎖的帳號會被拒絕；標註者帳號會寫入 `labels.annotator`。登入狀態以簽章 cookie 維持（預設 12 小時），授權可由使用者在 Special:OAuthManageMyGrants 撤銷。社群公告草稿與完整說明見 `docs/ANNOTATION.md`。

## 8. 更新

```bash
cd "$HOME/zhwiki-vandal-bot"
git pull                # 或重新解壓
bash toolforge/setup.sh
toolforge jobs restart vandal-bot
toolforge jobs restart annotator
```

更換模型時：只替換 `artifacts_gbdt/`（`model.joblib`、`feature_meta.json`、`thresholds.json`），再 `job restart`。
**`feature_meta.json` 的 `feature_names` 必須和 runtime `section_feature_names + NUMERIC_FEATURES` 完全一致**，否則 `--check` 會失敗。

## 9. 重訓（GBDT）

```bash
cd "$HOME/zhwiki-vandal-bot"
venv/bin/python -m tools.build_sections --data data/dataset.jsonl --out data/sections.jsonl --workers 4
venv/bin/python -m tools.train_gbdt --data data/sections.jsonl --out artifacts_gbdt --test-after 2026-11-05T00:00:00Z
```

Toolforge 的 CPU 較少，`--workers 4` 比較穩；也可以在本機訓練後只上傳 `artifacts_gbdt/`。

## 10. 停止 / 回滾

```bash
# 本地
touch STOP

# on-wiki：把 User:BSROrMaybeBot/Run 改成 False

# Toolforge
toolforge jobs delete vandal-bot

# 回滾到上一個 config / artifacts
git checkout -- config/config.toml
toolforge jobs restart vandal-bot
```

## 11. 正式寫入的前提

1. BRFA 批准 + trial
2. shadow 至少 1–2 週，人工抽查 precision ≥ 0.99
3. 先 `dry_run=false` + `trial_mode=true` + canary
4. 每日看 `reports/dashboard.md`、`reports/review_queue.jsonl`
5. 出現誤判：`touch STOP`、記下 revid、用 `tools/add_hard_negative.py` 加回再重訓


## 用 OAuth 上傳（不用 ssh，最保險）

只能上傳 zip；OAuth 會忽略 `.venv`、`node_modules`、`.git`，但**不會**忽略大檔案以外的任何東西，所以請手動排除資料檔。

### 1. 打包（約 900 KB）

```bash
cd zhwiki-vandal-bot
mkdir -p dist
tar --exclude='.venv*' --exclude='venv' --exclude='data' --exclude='reports' \
    --exclude='artifacts*' --exclude='__pycache__' --exclude='*.pyc' \
    -czf dist/code.tar.gz toolforge config vendor README.md docs \
    requirements.txt requirements-transformer.txt vandalbot tools tests

# tar.gz 不行就直接用 python 打包（沒有 zip 指令時）
python3 - <<'PY2'
import pathlib, zipfile
skip = {".venv-gbdt", ".venv-transformer", ".venv", "venv", "data", "reports", "__pycache__"}
with zipfile.ZipFile("dist/code.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in pathlib.Path(".").rglob("*"):
        if p.is_dir() or any(part in skip for part in p.parts) or p.suffix == ".pyc":
            continue
        if p.parts[0].startswith("artifacts"):
            continue
        if not p.parts[0] in {"toolforge", "config", "vendor", "docs", "vandalbot", "tools", "tests", "README.md", "requirements.txt", "requirements-transformer.txt"}:
            continue
        z.write(p, p.as_posix())
PY2
ls -lh dist/code.zip
```

> 不要把 `data/`、`reports/`、`artifacts*/` 放進 zip：OAuth 有 100 KB 大小限制外的檔案都很快，但大模型會讓上傳失敗。

### 2. 在 Toolforge 建立 tool

1. <https://toolsadmin.wikimedia.org/tools/> → **Create tool**
2. Tool name：`zhwiki-vandal-bot`
3. 建議勾選：`Create a new tool`、`NFS`

### 3. 建立 OAuth consumer

1. <https://meta.wikimedia.org/wiki/Special:OAuthConsumerRegistration/propose>
2. **Application name**：`zhwiki-vandal-bot uploader`
3. **Consumer version**：`OAuth 2.0`
4. **Callback URL**：`http://127.0.0.1:8730/oauth/callback`
5. **Git repository**：留空或填你的 repo
6. 權限動作：只需預設（讀取自己的使用者資訊）
7. 送出後把 `Client ID` / `Client secret` 存好

### 4. 下載 toolforge-cli

```bash
pip install toolforge-cli
# 或
curl -fsSL https://github.com/wikimedia/toolforge-cli/releases/latest/download/toolforge-cli -o toolforge-cli
chmod +x toolforge-cli
```

### 5. 上傳

```bash
toolforge-cli login --consumer-key <CLIENT_ID> --consumer-secret <CLIENT_SECRET>
toolforge-cli tool upload zhwiki-vandal-bot dist/code.zip
```

會開瀏覽器要求授權；授權後上傳完成，終端機會顯示 revision。

### 6. 之後的更新

```bash
python3 - <<'PY2'
import pathlib, zipfile
skip = {".venv-gbdt", ".venv-transformer", ".venv", "venv", "data", "reports", "__pycache__"}
with zipfile.ZipFile("dist/code.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in pathlib.Path(".").rglob("*"):
        if p.is_dir() or any(part in skip for part in p.parts) or p.suffix == ".pyc":
            continue
        if p.parts[0].startswith("artifacts"):
            continue
        if not p.parts[0] in {"toolforge", "config", "vendor", "docs", "vandalbot", "tools", "tests", "README.md", "requirements.txt", "requirements-transformer.txt"}:
            continue
        z.write(p, p.as_posix())
PY2
toolforge-cli tool upload zhwiki-vandal-bot dist/code.zip
toolforge-cli tool build zhwiki-vandal-bot --build-command "bash toolforge/setup.sh"
```

### 7. 模型檔案

模型（`artifacts/model.npz` 等，約 11 MB）**不要**放進 zip。用下列任一方式：

**A. NFS 直接複製（需要 ssh，最簡單）**

```bash
bash toolforge/upload_artifacts.sh zhwiki-vandal-bot
```

**B. 在 tool 上訓練**

```bash
toolforge-cli tool shell zhwiki-vandal-bot
cd ~
bash toolforge/setup.sh
python -m tools.build_dataset --days 35
python -m tools.train --data data/dataset.jsonl --out artifacts
```

**C. 用 `toolforge-cli tool file` 上傳單一檔案**（版本支援時）

```bash
toolforge-cli tool file upload zhwiki-vandal-bot artifacts/model.npz --target artifacts/model.npz
```

### 8. 驗證

```bash
toolforge-cli tool shell zhwiki-vandal-bot
python -m vandalbot.daemon --config config/config.toml --check
toolforge jobs list
toolforge jobs logs vandal-bot
```

### OAuth 上傳常見錯誤

| 訊息 | 原因 | 處理 |
|---|---|---|
| `401 Unauthorized` | CLIENT_ID/SECRET 錯或已失效 | 重新產生 OAuth consumer |
| `file too large` | zip 超過限制 | 排除 `data/`、`artifacts*/`、`.venv*` |
| `tool not found` | tool 名稱不符 | 用 <https://toolsadmin.wikimedia.org/> 的英文名稱 |
| `build failed` | `requirements.txt` 需要網路 | 用 `vendor/wheels/`（見下）或改用 ssh 部署 |

## 12. 常見問題

| 症狀 | 原因 | 處理 |
|---|---|---|
| `--check` 說 GBDT artifact missing | `artifacts_gbdt/` 沒上傳 | 上傳 `model.joblib`、`feature_meta.json`、`thresholds.json` |
| `feature_meta` mismatch | 程式更新後特徵順序變了 | 重訓或換回匹配的 model |
| `python not found` | 沒跑 `setup.sh` | `bash toolforge/setup.sh` |
| annotator 啟動失敗 | 沒設 OAuth 環境變數 | 設定 `ANNOTATOR_OAUTH_CLIENT_ID`、`ANNOTATOR_OAUTH_CLIENT_SECRET`、`ANNOTATOR_OAUTH_REDIRECT_URI` |
| `database is locked` | NFS + WAL | `run-bot.sh` 已設 `ZWVB_SQLITE_JOURNAL=DELETE` |
