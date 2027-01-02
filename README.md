# zhwiki-vandal-bot

用神經網路協助中文維基百科反破壞的**可訓練、可審計、預設唯讀**的機器人框架。

> **先講清楚：這個專案預設不會改維基百科。**
> 中文維基百科的〈[機械人方針](https://zh.wikipedia.org/wiki/Wikipedia:%E6%A9%9F%E6%A2%B0%E4%BA%BA%E6%96%B9%E9%87%9D)〉明文規定：「機械人未經許可，嚴禁操作」「運行全自動機器人前必須[提出申請](https://zh.wikipedia.org/wiki/Wikipedia:%E6%9C%BA%E5%99%A8%E4%BA%BA/%E7%94%B3%E8%AF%B7)」。
> 本專案把「全自動」做成一個**受多層閘門控制的執行模式**，而不是繞過社群審批的捷徑。預設 `dry_run = true`，只評分、只記錄、不回退。

## 這是什麼

一個以最近更改（RecentChanges）為輸入的破壞編輯評分器與處置流程：

```
zh.wikipedia API
      │  recentchanges（唯讀）
      ▼
  候選過濾 ──► 批次抓取修訂內容 ──► 字元級 diff
      │                                   │
      │                                   ▼
      │                     特徵：新增/刪除文字、編輯摘要、
      │                     頁面標題、匿名/臨時帳號、規則訊號
      │                                   │
      │                                   ▼
      │                     DAN 神經網路（NumPy，CPU 可跑）
      │                                   │
      │                         Platt 機率校準
      │                                   │
      ▼                                   ▼
  LTA 觀察名單 ───────────────► 安全閘門（safeguards）
                                          │
                    ┌─────────────────────┼─────────────────────┐
                    ▼                     ▼                     ▼
                 skip/review           dry-run              回退 + 警告
                    │                     │                     │
                    └────────────► SQLite / audit.jsonl / dashboard.md
```

- **模型**：四路 mean-pooling embedding（新增文字、刪除文字、摘要＋標題、完整變更段落 context）＋ 數值特徵 → 兩層 ReLU → sigmoid。變更段落以空行切段，保留段落內未變更文字，並用 `<DEL>...</DEL>`／`<INS>...</INS>` 標記刪除與新增；context 使用獨立 1,024-token bag（title/comment meta bag 維持 96 tokens）。手寫反向傳播，只需 `numpy`，不需要 GPU 或 PyTorch。部署採用 4 個 context-bag DAN 成員的機率平均 ensemble（`kind = "ensemble"`）。
- **標籤**：[[WP:VIP]] 存檔中「已封禁/已鎖定」且附 diff 的提報（高精度、量少）＋ 帶 `mw-reverted` 標籤的編輯（量大、較吵）。負樣本為存活至少 3 天的隨機主命名空間編輯。
- **回退方式**：預設 `revert_method = "undo"`（`action=edit` + `baserevid`，需要 `edit` 權限）；若之後取得 `rollback` 權限，可切回 `"rollback"`。
- **LTA**：從〈[持續出沒的破壞者](https://zh.wikipedia.org/wiki/Wikipedia:%E6%8C%81%E7%BB%AD%E5%87%BA%E6%B2%A1%E7%9A%84%E7%A0%B4%E5%9D%8F%E8%80%85)〉整理出**窄範圍**的觀察規則；命中只提高人工複核優先級，**不單獨構成回退理由**。
- **安全**：`{{bots}}`/`{{nobots}}`、白名單、**`extendedconfirmed` 與 `bot` 群組永不回退**、速率限制、同一用戶/頁面冷卻、修訂衝突檢查、頁面保護檢查、連續錯誤自動暫停、`STOP` 檔案、trial/canary 模式、威脅內容只告警不回退。

## 快速開始

需求：Python 3.11+、`numpy`、`requests`。不需要 GPU。

```bash
cd zhwiki-vandal-bot
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 1. 單元測試（含數值梯度檢查）
make test

# 2. 收集 VIP 存檔（唯讀）
make vip

# 3. 建立資料集（唯讀；預設 35 天、1800 正 + 2500 負（另加 VIP 正樣本））
make dataset

# 4. 訓練 + 時間切分評估，產出 artifacts/
make train

# 5. 檢查模型/設定（GBDT 需要 scikit-learn）
make check

# 6. 對最近 15 分鐘的最近更改做一次 shadow 評分
make once

# 7. 單筆除錯：看模型對某個 diff 的評分與安全理由
python -m tools.score_diff --revid 95582737

# 8. 快速人工標註（本機網頁 UI）
python -m tools.annotate --data reports/review_queue.jsonl --port 8765
# 打開 http://127.0.0.1:8765/
```

`make once` 會讀取真實最近更改、抓取修訂、評分、把「本來會回退」的編輯寫入 `reports/audit.jsonl` 與 `reports/review_queue.jsonl`，但**不會寫入維基百科**。

> 上面是原本的 base-distribution 快速流程；2026-12-22 起改用 production-distribution 重訓（`tools/build_live_dataset.py`、`tools/build_production_dataset.py`、`tools/split_production_data.py`），2026-12-23 再加入變更段落 context（`tools/add_paragraph_context.py`），結果見「目前模型表現」。

## Cascade（預設開啟）

模型前先跑便宜規則：trusted groups、redirect、繁簡轉換、空白/標點/模板格式變更。
只訓練 35 天窗口的 DAN，不把多年歷史的 `mw-reverted` 全部塞進訓練。

- [Cascade 設計](docs/CASCADE.md)
- 設定：`[cascade] enabled/skip_format/skip_redirect`

## Transformer（已用 CUDA 實驗；暫不部署）

已加入 `config/transformer.toml`、`vandalbot/transformer.py`、`tools/train_transformer.py`。

- 2026-12-22 以本機 RTX 3070 Ti（CUDA）微調 `hfl/chinese-roberta-wwm-ext` 3 epochs，訓練資料為 22,146 筆 production-like rows。
- 單獨在 production holdout：2026-12-16 AP **0.3712** / AUC **0.7411**；2026-12-17 AP 0.3517 / AUC 0.6736；live 2026-12-21–22 AP 0.1507 / AUC 0.6991。
- 與 4-DAN ensemble 以 0.5/0.5 混合後：2026-12-16 AP 0.4278 / AUC 0.7882；2026-12-17 AP 0.4114 / AUC 0.6796；live AP 0.1567 / AUC 0.7333。
- 部署仍用 CPU-friendly 的 4-DAN ensemble；Transformer 需要 PyTorch、模型檔與 CPU 推論時間，暫不切換。
- 舊的 1 epoch CPU 實驗（test AP 0.612、`ready=false`）只作歷史紀錄。
- 詳細：[docs/TRANSFORMER.md](docs/TRANSFORMER.md)

## GBDT（章節＋元數據）— 實驗中，暫不部署

GBDT 版本（`config/gbdt.toml`、`artifacts_gbdt/`）使用完整章節變更＋元數據，但實測發現**時間特徵洩漏**：樹的根節點大量使用 `hour_cos`，導致不同時段的 live 編輯全部得到 0.993–0.995。移除時間特徵後，test AP 掉到 0.776、precision 不足，`ready=false`。

- 部署預設已切到 4 模型 production ensemble（`kind="ensemble"`）；GBDT 只保留作研究
- GBDT 只保留作研究，不要拿去自動回退
- 詳細除錯：[docs/GBDT.md](docs/GBDT.md)

## 目前模型表現（2026-12-23 重訓後）

目前部署的 `artifacts/ensemble/` 是 **4 個 context-bag DAN 成員的機率平均**，已用 production-distribution 資料重訓。這版把 diff 所在段落的完整文字（以空行切段）當作獨立 context 輸入，並以 `<DEL>...</DEL>`／`<INS>...</INS>` 標記刪除與新增；title/comment 的 meta bag 維持 96 tokens，context bag 最多 1,024 tokens。

- 基礎資料：4,890 筆（VIP、`mw-reverted`、隨機負樣本）。
- production-like 資料：從 recent changes 抽取的 23 個日期、19,223 筆由非 trusted groups 帳號（主要為臨時/新帳號）產生的編輯。標籤為 `mw-reverted`，或由另一位使用者對該修訂做的 `mw-manual-revert` / `mw-undo` / `mw-rollback`；只有本人回退的列排除。2026-12-13 與 2026-12-16 留作 validation/test，其餘 17,256 筆加入訓練。
- live 訓練資料：2026-12-18–20 實際由機器人評分的 1,387 筆 live 候選。
- 最終訓練 **23,533 筆**。模型選模使用 2026-12-13 production validation 與 live validation；ensemble 門檻以 2026-12-13 production validation 選出。
- 段落 context：由 old/new revision 內容計算；既有資料可用 `tools/add_paragraph_context.py` 補上，新抓取的資料由 `tools/build_dataset.py` 直接寫入 `paragraph_context`。

以下排名指標限制在 Automoderator 有回傳 Lift Wing 分數的共同列：

| 留出測試集 | 筆數（正） | test AP | test ROC-AUC |
|---|---:|---:|---:|
| production 2026-12-16 | 939 (155) | **0.4584** | **0.7715** |
| production 2026-12-17（額外留出） | 886 (89) | **0.3689** | **0.6715** |
| live 2026-12-21–22 | 923 (49) | 0.1282 | **0.7118** |

- 與前版 4-DAN（2026-12-22）相比，同一批共同列上 AP 由 0.4272→0.4584（2026-12-16）、0.3617→0.3689（2026-12-17）、0.1094→0.1282（live），AUC 也全部提升。這些是較成熟的 production holdout，比舊 base holdout 更接近實際候選流。
- 最新 live 區塊的標籤較新、尚未成熟；本版 AP 0.1282 仍低於 AutoModerator 的 0.1622，但已高於前版 0.1094，AUC 0.7118 則高於 AutoModerator 的 0.6942。在較成熟的 production holdouts，新模型明顯高於 AutoModerator（見下一節）。
- 嚴格依 `precision ≥ 0.99 / recall ≥ 0.10` 的標準，validation 選到的門檻約 `0.907`（precision 1.0、recall 0.0227），訓練器的自動檢查因此仍記為 **`ready=false`**。2026-12-23 操作者明確要求把部署模型的 `thresholds.ready` 設為 `true`，並以 `auto=0.95` 運作（validation precision 1.0 / recall 0.0057；config 不再使用 `allow_unready_model` override）。`trial_mode=true` 不變，自動回退只會在 canary 頁面發生。新模型在 0.95 的 holdout 結果是 2026-12-16 1 TP / 0 FP、2026-12-17 1 TP / 0 FP、live 0 TP / 1 FP。
- 2026-12-22 的前版 CUDA transformer 實驗（單獨 AP 0.3712 / AUC 0.7411；與前版 4-DAN 混合後 2026-12-16 AP 0.4278 / AUC 0.7882、2026-12-17 AP 0.4114、live AP 0.1567）未包含這版的 context 特徵，也未重新部署；2026-12-23 起 transformer 的訓練與推論輸入也改為變更段落格式。詳見 [docs/TRANSFORMER.md](docs/TRANSFORMER.md)。完整新舊比較見 `artifacts/context_comparison.json`，前版見 `artifacts/production_comparison.json`。

## Live shadow A/B（現行模型 vs 舊 production 模型）

`config/config.toml` 的 `[ab_test]` 開啟後，daemon 會讓現行模型與舊模型同時為每一筆 live
候選評分；**現行模型仍是唯一會動作的模型**，舊模型只做 shadow。每筆候選會寫入
`reports/ab_shadow.jsonl`，包含兩邊的 score/logit、threshold、`primary_action`、
`ab_ready`、`ab_above_threshold` 等欄位，供之後做配對分析。

`[ab_test].enabled` 控制靜態舊 production baseline；待升級候選的 live A/B 只要
`artifacts/.ensemble_candidate/` 存在就會自動啟用。

`ab_above_threshold` 預設使用 baseline 自己的 `thresholds.json` auto；目前舊 production
baseline 是 `auto=0.995 / ready=false`。若想和現行模型用同一個 operating point 比較，
可在 `[ab_test]` 設 `auto_threshold = 0.95`；log 內仍保留原始分數，可離線掃描門檻。

- 目前 baseline 是 `artifacts/ensemble_previous`，即 commit `e1b27ec` 的上一版 production
  ensemble（無 context）。這個目錄不進 git，需用
  `python -m tools.materialize_old_ensemble --commit e1b27ec --out artifacts/ensemble_previous`
  產生，並上傳到 Toolforge。
- 若有待測試的新候選模型（`artifacts/.ensemble_candidate`），daemon 會把 shadow 來源切換成候選
  模型，log 的 `ab_label` 為 `candidate`；候選被替換或移除後才回到上面的舊 production baseline。
- 2026-12-21–22 live holdout（928 筆、49 正）的初步 ranking 比較：現行模型 AP 0.1282 /
  AUC 0.7118，舊 production 模型 AP 0.1094 / AUC 0.7057。兩者都是 shadow/ranking 比較；
  真正的隨機 action A/B 仍需社群與 BRFA 同意。

## 舊模型與歷史實驗（重訓前）

> 以下保留重訓前的舊模型結果與實驗紀錄；現行模型以「目前模型表現（2026-12-23 重訓後）」為準。

### 舊模型表現

> 下列數字由 `make train` 產生，測試集是**時間上更晚**的編輯，並非隨機切分。實際數字請以你重新訓練後的 `artifacts/metrics.json` 為準。

<!-- METRICS:BEGIN -->
本次在本機以 4,890 筆 diff 訓練（2,400 正、2,490 負；其中 656 筆 VIP、1,744 筆 `mw-reverted`），時間切分為 train 3,091 / val 545 / test 1,125。測試集完全在 cutoff 之後。

| 指標 | 數值 |
|---|---|
| test AP | **0.9427** |
| test ROC-AUC | **0.9503** |
| precision @ auto（0.8897） | **1.0000** |
| recall @ auto | **0.6482** |
| FPR @ auto | **0.0000** |
| test ECE | 0.0516 |
| VIP holdout（129 正 + 710 負）precision | **1.0000** |
| VIP holdout recall | **0.6667** |

當時部署的 `artifacts/ensemble/` 是 6 個模型的機率平均（baseline、seed 1/2/3，以及 `min_count=4`、`lr=0.002` 兩個多樣性成員）。門檻以 validation 與 VIP holdout 選出，並用 0.995 作安全邊際（高於 0.99 目標）：

| 指標 | 數值 |
|---|---|
| test AP | **0.9533** |
| test ROC-AUC | **0.9588** |
| precision @ auto（0.8428） | **1.0000** |
| recall @ auto | **0.7253** |
| VIP holdout precision | **1.0000** |
| VIP holdout recall | **0.7287** |

> 這些是離線 holdout 數字，不等於上線 precision。換 random seed 後，單一 seed 的 precision 會上下變動，baseline 的 1.0 有種子運氣成分；因此部署改用 ensemble。ensemble 已接入 daemon（`kind = "ensemble"`），重訓流程見 [docs/TRAINING.md](docs/TRAINING.md) 與 `tools/build_ensemble.py`。
>
> 實際 3 小時 shadow（trial 關閉、dry_run 仍 true）中，833 筆編輯有 2 筆 would-revert，兩筆都較可能是善意大幅改寫/新增；另有 1 筆 threat 詞表誤觸。**這正是預設 dry-run + trial 的原因。**
>
> 我們也試過把 VIP 全歷史（42,915 筆提報）＋ 90 天全部 `mw-reverted` 拿來訓練；結果在乾淨 holdout 上 precision 掉到 0.328，證明「更多歷史資料」不等於「更好的標籤」。詳見 [全歷史實驗](docs/ALL_HISTORY.md)。
>
> 另外用七位巡查員的 revert/rollback 歷史訓練：最近 60 天版本在巡查員 holdout 把 recall 由 0.602 提到 0.635，但 clean holdout 仍是 P 0.992 / R 0.627，低於 baseline 的 P 1.0 / R 0.648，`ready=false`；只適合當 review/ensemble 訊號。詳見 [巡查員歷史實驗](docs/PATROLLER_HISTORY.md)。
<!-- METRICS:END -->

## 與 Automoderator 的比較

zh.wikipedia 的 Automoderator 目前啟用 Wikimedia 的 **Revert Risk 多語言模型**（`MediaWiki:AutoModeratorMultilingualConfig.json`：`EnableMultilingual = true`、`EnableLanguageAgnostic = false`、門檻 `0.995`；語言無關的舊設定門檻為 `0.99`，目前未啟用）。本節比較的是**評分模型**，不是整個機器人的實際動作。

### 生產分佈比較（2026-12-23 重訓後）

下表只計入 AutoModerator 有回傳 Lift Wing 分數的共同列：

| 留出測試集 | context 4-DAN AP / AUC | AutoModerator AP / AUC | 前版 4-DAN AP / AUC |
|---|---:|---:|---:|
| production 2026-12-16 | **0.4584 / 0.7715** | 0.3151 / 0.7097 | 0.4272 / 0.7623 |
| production 2026-12-17 | **0.3689 / 0.6715** | 0.2097 / 0.6329 | 0.3617 / 0.6563 |
| live 2026-12-21–22 | 0.1282 / **0.7118** | **0.1622** / 0.6942 | 0.1094 / 0.7040 |

- 在較成熟的 production holdouts，本專案的 context 模型明顯優於 AutoModerator 與前版；在最新的 live 標籤上，AutoModerator 的 AP 仍較高（0.1622 vs 0.1282），但本版 AP 與 AUC 都已高於前版。後者可能同時反映標籤成熟度、日期差異與模型差異，不能當成穩定的 production 結論。
- AutoModerator 的設定門檻 `0.995` 在這三批測試中都沒有產生回退；本專案已由操作者將模型設為 `ready=true`，並以門檻 `0.95`（trial/canary）運作。因此這仍是 ranking 比較，不是實際動作的 A/B。
- 前版 4-DAN 與本機 CUDA transformer 的混合實驗（基於舊輸入）曾把 ranking 再提升；這版尚未重新訓練 transformer，因此目前不把它計入部署。
- 真正的線上 A/B 需要把真人編輯隨機分派並修改 Automoderator 設定，需社群/BRFA 同意；目前不應由工具帳號自行做。
- 標籤是弱標籤（`mw-reverted` 或手動回退；存活編輯作負樣本），Automoderator 另有新頁面、bot、使用者權限等略過規則，本專案也有安全閘門。完整數字與 operating point 見 `artifacts/context_comparison.json`；前版實驗見 `artifacts/production_comparison.json`。

### 重訓前的歷史

- 舊 6 成員 ensemble 在原本的 base holdout 上 AP 0.9515 vs AutoModerator 0.6891，但在 2026-12-18–20 的 live shadow 上 AP 約 0.10 vs 0.30；這暴露了 base 資料與實際候選流的負樣本分佈差異（舊 base holdout 負樣本約 87% 不是臨時帳號，live 候選流負樣本約 64% 是臨時帳號），也促成這次 production-distribution 重訓。
- 舊的詳細結果與門檻表保留在下方「重訓前的 Automoderator 比較（歷史）」，原始輸出在 `artifacts/automoderator_comparison.json` 與 `artifacts/live_shadow_ab.json`。

## 重訓前的 Automoderator 比較（歷史）

### 離線 holdout 比較

中文維基百科的 Automoderator 目前啟用 Wikimedia 的 **Revert Risk 多語言模型**（`MediaWiki:AutoModeratorMultilingualConfig.json`：`EnableMultilingual = true`、`EnableLanguageAgnostic = false`、門檻 `0.995`；舊的語言無關設定 `MediaWiki:AutoModeratorConfig.json` 另保留 `very-cautious` = `0.99` 的門檻供參考）。本專案用同一批時間切分測試資料，直接比較兩邊的**評分模型**：

- 測試集：`test_after = 2026-11-05T00:00:00Z`，共 1,125 筆主命名空間編輯。
- 可比較資料：Lift Wing 在 1,082 筆上同時回傳兩個 Revert Risk 模型的分數（406 正、676 負）；另有 43 筆因 parent revision 不存在而無法取得 Revert Risk 分數。以下數字都在這 1,082 筆交集上計算。
- 本專案分數：當時部署的 6 成員 ensemble，實際門檻為 `0.84283`。

| 排名指標 | 本專案 ensemble | Automoderator / Revert Risk 多語言 | Revert Risk 語言無關（備查） |
|---|---:|---:|---:|
| test AP | **0.9515** | 0.6891 | 0.6971 |
| test ROC-AUC | **0.9560** | 0.7865 | 0.8207 |

| 各自的實際門檻 | 門檻 | test precision | test recall |
|---|---:|---:|---:|
| 本專案 ensemble | 0.84283 | 1.0000 | **0.7192** |
| Automoderator（多語言，zhwiki） | 0.995 | 1.0000 | 0.0025 |
| 語言無關模型（備查） | 0.99 | 1.0000 | 0.0025 |

即使將兩個模型都重新在 validation 上選到 precision ≥ 0.99（不要求最低 recall）：

| 模型 | validation 選出的門檻 | test precision | test recall |
|---|---:|---:|---:|
| 本專案 ensemble | 0.78653 | 0.9901 | **0.7389** |
| Automoderator 多語言 | 0.98623 | 1.0000 | 0.0074 |
| 語言無關模型 | 0.99285 | 1.0000 | 0.0025 |

> 這是離線評分比較，不是線上 A/B 測試。標籤來自本專案資料集（VIP、`mw-reverted`、隨機負樣本），本身有噪音與選擇偏差；Automoderator 另有新頁面、bot、使用者權限等略過規則，本專案也有更多安全閘門，兩邊的實際部署行為仍會不同。重現方式：`python -m tools.compare_automoderator --config config/config.toml`；結果輸出在 `artifacts/automoderator_comparison.json`，Lift Wing 分數則快取在 `data/automoderator_scores.json`。

### 舊 6 成員模型的實時 shadow 測試（2026-12-22）

真正的線上 A/B（把真人編輯隨機分配給 Automoderator 與本專案、實際回退其中一邊）需要修改 Automoderator 設定並取得社群同意；本工具帳號不能也不應自行做。因此這次做的是 **live shadow A/B**：不改動任何維基編輯，只用機器人自 2026-12-18 14:21 UTC 起在 `data/state.sqlite3` 實際評分過的 3,348 筆候選編輯，比較本專案分數與 Automoderator 目前啟用的 multilingual Revert Risk（v4，門檻 0.995）。

取樣與標籤：候選編輯需至少 2 天前（讓回退有時間出現），且讀得到修訂與 Lift Wing 分數；標籤採用 `mw-reverted` tag，或後續由其他使用者對該修訂做的 `mw-manual-revert` / `mw-undo` / `mw-rollback`，只有自己回退的 9 筆排除。最後樣本 1,384 筆（122 正、1,262 負）。這是機器人評分過的候選流，不是全站主命名空間的隨機抽樣。

| 指標 | 本專案 ensemble | Automoderator / Revert Risk 多語言 |
|---|---:|---:|
| live AP | 0.1013 | **0.3017** |
| live ROC-AUC | 0.5524 | **0.7416** |
| 實際門檻 | 0.84283 | 0.995 |
| precision @ 門檻 | 0.1029 | 0.0000（0 TP、0 FP） |
| recall @ 門檻 | **0.7787** | 0.0000 |
| TP / FP / FN / TN | 95 / 828 / 27 / 434 | 0 / 0 / 122 / 1,262 |

（Automoderator 在 0.995 門檻對這批樣本沒有做任何回退，所以 precision 無法定義，表中記為 0。若把它的門檻降到 0.95，同批 live 樣本的 precision 是 1.000、recall 0.041；本專案在 0.95 時 precision 0.103、recall 0.615。）

這個結果和離線 holdout 相反，主因是**分佈轉移**：離線測試集的負樣本只有 95/710（13%）是臨時帳號，但機器人實際的候選流已排除 trusted groups，live 樣本的負樣本有 806/1,262（64%）是臨時帳號。模型在舊 holdout 上學到的分數分佈不能直接套到這個候選流；在候選流上，它會把大量善意的新手/臨時帳號編輯評成高分。因此較早的「本專案優於 Automoderator」只成立在該離線資料集上，**不是** production 結論。

當時的下一步（部分已在 2026-12-22 production 重訓中實作）：

1. 維持 `trial_mode=true`，在重新校正前不要開 trial mode off。
2. 從實際候選流抽 hard negative（特別是高分但未回退的新手/臨時帳號編輯）加入訓練與 validation。
3. 以候選流的 prevalence 重新校準 threshold，並建立 live shadow 指標持續監控 precision。
4. 若要做真正的線上 A/B，先取得 BRFA/社群同意並與 Automoderator 的設定變更一起規劃。

完整數據（含 threshold sweep、漏斗與標籤定義）在 `artifacts/live_shadow_ab.json`。

## 檔案結構

```
vandalbot/
  config.py        TOML 設定、密鑰只從環境變數讀取
  wiki.py          MediaWiki API client（maxlag、重試、OAuth2/bot password）
  diff.py          字元級 diff（前後綴修剪、長頁面保護）
  features.py      tokenizer、數值特徵、規則訊號
  lexicons.py      可審計的侮辱/威脅/垃圾訊息詞表
  model.py         DAN 模型、手寫反向傳播、Adam、Platt 校準
  ensemble.py      多模型機率平均
  feedback.py      解析討論頁的誤判回報模板
  metrics.py       AP、ROC-AUC、PR、ECE（不依賴 sklearn）
  thresholds.py    模型門檻與校準參數
  lta.py           LTA 規則載入與比對（review-only）
  safeguards.py    所有寫入前的獨立閘門
  actions.py       回退、警告、告警、審計
  daemon.py        長駐 worker / --once 模式
  eventstream.py   EventStreams wakeup watcher（降低輪詢延遲）
  talk_archive.py  依月份存檔指定使用者討論頁
  store.py         SQLite：去重、審計、速率限制狀態
  report.py        本機 dashboard
annotator/         本機標註 UI（index.html / style.css / app.js）
toolforge/         Toolforge setup / jobs.yaml / runners
tools/
  collect_vip.py   抓取並解析 VIP 月存檔
  fetch_lta.py     解析 LTA 索引，產生待人工審核的 JSON
  score_diff.py    對單一修訂評分（除錯/審計）
  annotate.py      快速人工標註本機網頁 UI
  apply_annotations.py 把人工標籤套回訓練資料
  collect_feedback.py 從討論頁收集 extendedconfirmed 的誤判標記
  build_ensemble.py 建置多模型 ensemble
  monthly_retrain.py 每月回饋重訓、月份品質篩選與安全晉升
  compare_automoderator.py 與 Automoderator 的 Revert Risk 模型比較
  build_tempnew.py 建立「所有被回退的臨時/新帳號」實驗資料集
  compare_variants.py 比較 baseline 與 temp/new 變體
  stability.py     多時間切點、bootstrap、門檻掃描
  build_dataset.py 建立 diff 資料集（可續傳、平行唯讀抓取；含 `paragraph_context`）
  add_paragraph_context.py 為既有資料集補上變更段落的 `<DEL>`/`<INS>` context
  build_live_dataset.py 把 bot 的 live 候選流轉成有標籤的資料集
  build_production_dataset.py 收集非 trusted groups 的 production-like 編輯
  split_live_data.py / split_production_data.py 建立 chronological splits
  train.py         訓練、校準、時間切分評估、門檻選擇
  train_transformer.py 以 CUDA/CPU 微調中文 RoBERTa（未部署）
tests/             單元測試（含梯度檢查）
config/
  config.toml      預設 shadow 設定
  lta_rules.toml   人工整理的 LTA 觀察規則
docs/
  ARCHITECTURE.md  設計與資料流
  TRAINING.md      資料、模型、評估細節
  DEPLOYMENT.md    申請、測試、部署、監控
  BRFA.md          中文 BRFA 申請草稿
  SAFETY.md        失效模式與安全論證
  DATA.md          標籤偏差與資料卡
  EXPERIMENTS.md   種子變異、temp/new 實驗、live shadow 結果
  ALL_HISTORY.md   全歷史 VIP + 90 天 mw-reverted 實驗與失敗分析
  PATROLLER_HISTORY.md 七位巡查員 revert/rollback 歷史實驗
  CLUEBOT_NG.md    ClueBot NG 風格架構對照與貝氏＋ANN 實驗
  GBDT.md          完整章節變更＋元數據的 GBDT 模型
  TRANSFORMER.md   Transformer 訓練/部署與目前結果
  ANNOTATION.md    快速人工標註程式（本機 UI、Toolforge 實例與社群公告草稿）
```

## 為什麼不直接開一個「全自動回退」按鈕

1. **政策**：未經 BRFA 批准運行全自動機器人，管理員可以直接封禁帳號；操作者要為每一筆編輯負責。
2. **誤判成本**：反破壞模型的假陽性會傷害善意編者，比少回退幾筆破壞更嚴重。`mw-reverted` 標籤本身包含內容爭議下的善意回退，不是「破壞」的完美標籤。
3. **可逆性**：回退是公開、可看見的操作；錯誤回退會出現在歷史、監視清單與用戶討論頁。
4. **安全設計**：本專案的預設值是 `dry_run=true`、`trial_mode=true`、只允許 canary 頁面；要進入正式寫入，必須同時改設定、通過 `--check`、完成 BRFA 測試期。

## Toolforge 部署

已附 `toolforge/`：

```bash
bash toolforge/setup.sh
toolforge envvars create ZWVB_BOT_NAME
toolforge envvars create ZWVB_OAUTH_TOKEN
toolforge envvars create ANNOTATOR_OAUTH_CLIENT_ID
toolforge envvars create ANNOTATOR_OAUTH_CLIENT_SECRET
toolforge envvars create ANNOTATOR_OAUTH_REDIRECT_URI https://<tool>.toolforge.org/oauth/callback
bash toolforge/start.sh
```

- `vandal-bot`：continuous job；寫入模式由 `config.toml` 的 `dry_run` / `trial_mode` 控制（目前部署為 `dry_run=false`、`trial_mode=true`）
- `annotator`：`https://<tool>.toolforge.org/`，MediaWiki OAuth 登入（僅 extendedconfirmed／sysop）；詳見下方「人工標註工具（社群使用）」
- `monthly-retrain`：每月依討論頁的誤判標記，以 production split 重訓 ensemble；只使用改善 validation AP 的月份。通過離線門檻的模型先放入候選目錄，由 daemon 做 live shadow A/B；通過 live A/B 才替換 `artifacts/ensemble/`。重訓資料 `data/splits_ctx_big/{train,val_prod,test_prod}.jsonl` 未進 git，Toolforge 上需另行上傳。
- `candidate-evaluator`：每日檢查待 live A/B 的候選模型；達到觀察期與樣本門檻後，通過就替換、失敗就刪除候選。
- 啟動／停止所有 jobs：`bash toolforge/start.sh` / `bash toolforge/end.sh`
- 切換 trial mode：`bash toolforge/trial-mode.sh off`（關閉 canary 限制並重啟 `vandal-bot`）；`on` 可恢復
- 詳細步驟與注意事項： [toolforge/README.md](toolforge/README.md)

## 人工標註工具（社群使用）

部署在 Toolforge 的標註 UI：`https://zhwiki-vandal-bot.toolforge.org/`（實際網址依 tool 名稱而定），以 MediaWiki OAuth 2.0 登入。

- **用途**：以修訂 diff 為單位，由受信任編輯者累積「破壞／善意」人工標籤，供日後重訓模型；不是機器人的即時控制台，按鍵不會觸發任何站內操作。
- **登入與權限**：以 MediaWiki 帳號登入；系統讀取 OAuth profile 的 `groups`，只允許 extendedconfirmed 或 sysop，被封鎖的帳號會被拒絕。
- **申請方式**：符合群組者直接開網址以 MediaWiki 帳號登入即可，不需要另外申請密碼。
- **資料與署名**：標籤存在 Toolforge 的 `data/annotations.sqlite3`；每次標註會把登入帳號寫入 `labels.annotator`，匯出的 JSONL 也包含 `annotator`。
- **登入狀態**：以 HMAC 簽章的 HttpOnly／SameSite cookie 維持，預設 12 小時；不保存 access token。使用者可在 [[Special:OAuthManageMyGrants]] 撤銷授權。
- **介面主題**：預設淺色；右上角可切換淺色／深色，偏好存在瀏覽器的 `localStorage`（每個瀏覽器各自儲存）。
- **簡繁顯示**：右上角可切換「原文／簡體／繁體」；使用內建 OpenCC `t2s`／`s2t`，只影響顯示文字，不改原始資料、標註或匯出。
- **不會自動套用**：annotator 標籤不會自動進入 `monthly-retrain`；需人工匯出、套用後重訓。日常誤報處理仍以討論頁 `/yes`、`/no` 為主。
- OAuth consumer 設定、環境變數與社群公告草稿見 [docs/ANNOTATION.md](docs/ANNOTATION.md)。

## 每月誤判回饋重訓

`config/config.toml` 的 `[feedback]` 開啟後，Toolforge 的 `monthly-retrain` job 每月會從
`User talk:BSROrMaybeBot` 收集 extendedconfirmed（或 sysop）使用者對誤判回報加上的標記：

- `{{User:BSROrMaybeBot/template:yes}}`：誤報確定 → 該修訂是善意編輯（label 0）；也接受 `{{/template:yes}}`、`{{/yes}}`
- `{{User:BSROrMaybeBot/template:no}}`：並非誤報 → 該修訂是破壞（label 1）；也接受 `{{/template:no}}`、`{{/no}}`

若授權使用者標記 `/yes`，且機器人當初的回退仍是該頁最新修訂，daemon 會自動撤銷該次回退（記為 `false_positive_undo`）；`/no` 僅用於回饋重訓。此流程每 5 分鐘檢查一次，可由 `feedback.auto_undo` 關閉。

### 沒人回報時仍可繼續自學

若討論頁的人工回饋長期不足，`monthly-retrain` 會改從 live shadow A/B 的候選流補充訓練標籤：

- 讀取 `reports/ab_shadow.jsonl` 最近 `auto_live_days`（預設 45）天的紀錄。
- 排除 `primary_action` 為 `revert`／`rollback` 的編輯，避免用 bot 自己的回退來訓練自己。
- 只納入修訂成熟 `auto_live_min_age_days`（預設 2）天、且主命名空間的修訂；標籤沿用 live A/B 的 `mw-reverted` tag。
- 正樣本上限 `auto_live_max_positives`（預設 500）、負樣本上限 `auto_live_max_negatives`（預設 2000），負樣本最多為正樣本的 `auto_live_negative_ratio`（預設 4）倍。
- 自動標籤以 `source = auto_live`、`weight = auto_live_weight`（預設 1.0）加入訓練，可調低權重以減少雜訊。人工回饋的 `tagged_at` 較晚，同一修訂會保留人工標籤。
- 前提是至少要有一個成熟的正樣本（`mw-reverted`）；否則該輪不產生自動標籤。

這些標籤仍要通過原本的月份 gating、離線 validation/test 檢查與 live A/B，候選模型才會替換部署模型。`mw-reverted` 只是社群回退的代理標籤，會混入正確回退與 bot 未偵測到的問題，品質低於人工 `/yes`、`/no`；若人工回饋恢復，會自動以人工標籤優先。

## 個人討論頁自動存檔

`[talk_archive]` 目前設定 `users = ["溿", "BSROrMaybeBot"]`：daemon 啟動時及每隔 6 小時，
會將這兩個討論頁中最新簽名日期屬於過去月份的 `==` 段落移到各自的月份存檔頁，保留頁首與
當月討論。`User talk:溿` 使用 `User talk:溿/存檔/YYYY/M月`；本 bot 自己的討論頁透過
`[talk_archive.patterns]` 使用 `User talk:BSROrMaybeBot/存檔/YYYY年/M月`，與其現有存檔索引一致。

> 存檔寫入需要 bot 帳號具 `skipcaptcha`。`confirmed` 群組本身含有這個權限，但中文維基的 ConfirmEdit 對少於 10 次編輯的使用者會暫時移除它（bot flag 可豁免）；`BSROrMaybeBot` 已達門檻並取得 `skipcaptcha`。
>
> 另外，中文維基的私有濫用過濾器 27（「編輯其他使用者的使用者頁面」）目前仍會擋下非 bot 帳號對 `User talk:溿` 的存檔編輯；`BSROrMaybeBot` 尚未取得 bot flag，需等 bot flag 或管理員在該 filter 加入例外後才能寫入。它自己的討論頁不受此 filter 影響。

### 如何標記

在討論頁建立一個 `== ... ==` 報告段落，放入被回退的修訂 diff 連結，再由 extendedconfirmed
使用者於同一段落加上對應模板即可。模板可以是獨立一行，也可以是縮排在報告段落內的回覆：

```wikitext
== 誤判回報：範例條目 ==
被回退的修訂：[[Special:Diff/12345678]]

說明：這是正常的內容更新，不是破壞。--~~~~

:{{User:BSROrMaybeBot/template:yes}} --~~~~
```

若確認不是誤判、機器的回退是正確的，則改用：

```wikitext
== 誤判回報：另一個條目 ==
被回退的修訂：[[Special:Diff/23456789]]

說明：檢查後確認這是破壞。--~~~~

{{User:BSROrMaybeBot/template:no}}
```

規則：

- 只接受 `allowed_groups`（預設 `extendedconfirmed`、`sysop`）使用者所加的模板；身分由討論頁修訂歷史判定，不是看簽名。
- 同一個 `==` 段落中的所有 diff 連結會套用同一個標籤；請一則回報放一個段落。
- 建議直接連到「被回退／被分類的那一筆原始修訂」；若連到 bot 自己的回退，工具會沿 parent 追回原始修訂。
- 模板請使用完整名稱，不要加 `subst:`。同一段落不要同時放 `yes` 和 `no`。
- 標籤可放在同一段落內的縮排回覆，不要求獨立新章節或獨立留言。

### 手動執行與安全晉升

```bash
make feedback   # 只收集標籤 → data/feedback_labels.jsonl
make retrain    # 收標籤 + 重訓 6 成員 ensemble + 安全晉升
```

`monthly_retrain.py` 會按 `tagged_at` 把回饋分成月份，先用 probe 模型逐月檢查 validation AP 是否提升；
只有 `delta ≥ month_min_improvement`（預設 0.0005）的月份才會被使用，改善的月份存到
`data/feedback/`，沒有改善（含無法解析）的月份存到 `data/feedback_rejected/`，狀態寫到
`data/feedback/status.json`。

接著用 production split 的 `train` 加上被接受的月份重訓 6 個 ensemble 成員；
validation/test 維持 production split 的 `val_prod` / `test_prod`，因此候選模型與現行模型
使用同一組留出資料。最終 ensemble 沿用目前部署的 `auto` threshold（由
`preserve_auto_threshold` 控制），並以 `feedback.target_precision` 與 `feedback.min_recall`
判斷候選是否 ready。

> 目前設定 `feedback.min_recall = 0.005`、`preserve_auto_threshold = true`。現行模型在
> `auto=0.95` 的 validation recall 約 0.0057；若把 `min_recall` 調回舊的 0.10，候選模型
> 會因未達 recall 而不會自動晉升。

`vandalbot/update_check.py` 會比較同一 test split 的新舊模型：只有當 validation AP 至少提升
`min_improvement`（預設 0.001）、`ready=true`、test precision ≥ 0.995，且
test precision/AP/recall 不退步超過 `promotion_tolerance`（預設 0.002）時，候選才進入
live A/B 階段。

**候選 live A/B（自升級第二階段）**：通過離線門檻的候選不會立刻替換，而是暫存在
`artifacts/.ensemble_candidate/`；daemon 會自動發現它，並以目前部署模型為現行模型、候選為
shadow 模型開始配對評分，寫入 `reports/ab_shadow.jsonl`（`ab_label=candidate`）。
每日的 `candidate-evaluator`（或下一次 `monthly-retrain`）會評估候選：

- 候選建立後至少觀察 `candidate_min_observation_days`（預設 7 天）。
- 只使用成熟修訂（`candidate_min_label_age_days`，預設 2 天），標籤為 `mw-reverted` tag。
- 至少 `candidate_min_rows`（100）筆、`candidate_min_positives`（10）筆正樣本。
- 候選 live AP 需比現行模型高至少 `candidate_min_improvement`（0.001），且 AUC 不退步超過
  `candidate_auc_tolerance`（0.002）。

通過才把候選移到 `artifacts/ensemble/`；否則刪除候選並保留現行模型。資料不足時候選會繼續
shadow，超過 `candidate_max_observation_days`（預設 60 天）仍不足則放棄。候選評估結果寫入
`reports/candidate_live_ab.json` 與 `reports/candidate_live_ab_history.jsonl`。
daemon 會自動偵測 manifest 變更並重新載入模型，不需重啟 job。`split.test` 仍必須與現行模型
相同，否則 `update_check` 會以 `test_split_mismatch` 拒絕。

也可手動比較兩份 metrics：

```bash
python -m tools.check_update \
  --candidate artifacts/.ensemble_staging/metrics.json \
  --current artifacts/ensemble/metrics.json
```

詳細設定見 [docs/TRAINING.md](docs/TRAINING.md)。

## 進入正式寫入的建議流程

1. 用 shadow mode 跑至少 1–2 週，累積 `audit.jsonl`。
2. 人工抽查「would-revert」清單，估算 precision；把誤判案例加入負樣本或白名單。
3. 建立機器人帳號（名稱含 `Bot`），用戶頁標明操作者與任務，套用 `{{bot}}`。
4. 在 [[Wikipedia:机器人/申请]] 提交 [[docs/BRFA.md]] 草稿，申請**小規模、可回退、有日誌**的 trial。
5. trial 期間只開 canary 頁面/用戶，維持低速率，逐日公開日誌。
6. BAG 批准、行政員授予 bot flag 後，才逐步放寬 `trial_mode` 與速率。
7. 永遠保留 `STOP` 檔案與 `dry_run` 開關；定期重訓與校準。

## 已知限制

- **標籤噪音**：`mw-reverted` 不是「破壞」的黃金標準；VIP 檢舉也可能有爭議。模型學到的是「會被回退的編輯」，不是「客觀破壞」。
- **語意能力有限**：字元/詞袋模型對長篇原創研究、細緻的 POV 改寫、引用造假不擅長；這些應留給人工或更大型的模型。
- **LTA 規則需維護**：破壞者會改名、換 IP、模仿摘要；規則命中只作複核訊號。
- **中文變體**：模型看過繁簡混合資料，但未做 OpenCC 正規化；特定變體/地區詞的召回可能較低。
- **不是 CheckUser**：不處理傀儡的私人證據、不存取非公開資料。
- **威脅/隱私內容**：只告警，不自動回退，避免把敏感內容複製到日誌或公開頁面。

## 授權與資料

- 程式碼：MIT（見 `LICENSE`）。
- 維基百科文字與 diff：CC BY-SA 4.0；資料集僅供模型訓練/研究，使用時請保留出處與授權。
- 模型權重是從上述資料訓練出的參數；散布時請一併說明資料來源與偏差。

## 參考

- [Wikipedia:機械人方針](https://zh.wikipedia.org/wiki/Wikipedia:%E6%A9%9F%E6%A2%B0%E4%BA%BA%E6%96%B9%E9%87%9D)
- [Wikipedia:机器人/申请](https://zh.wikipedia.org/wiki/Wikipedia:%E6%9C%BA%E5%99%A8%E4%BA%BA/%E7%94%B3%E8%AF%B7)
- [Wikipedia:当前的破坏/存档](https://zh.wikipedia.org/wiki/Wikipedia:%E5%BD%93%E5%89%8D%E7%9A%84%E7%A0%B4%E5%9D%8F/%E5%AD%98%E6%A1%A3)
- [Wikipedia:持续出没的破坏者](https://zh.wikipedia.org/wiki/Wikipedia:%E6%8C%81%E7%BB%AD%E5%87%BA%E6%B2%A1%E7%9A%84%E7%A0%B4%E5%9D%8F%E8%80%85)
