# GBDT：完整章節變更 ＋ 元數據

## 為什麼

神經模型（DAN）把 diff 截斷成 900 字，會丟掉：

- 哪些章節被改；
- 每個章節被刪掉多少；
- 是空白化、移除參考、移除分類，還是加入大量文字；
- 變更橫跨幾個章節。

GBDT 版本改用**完整章節變更記錄**，加上頁面／編輯者／摘要／標籤等元數據。

## 資料

`tools/build_sections.py` 重新抓每個 diff 的 parent/current 完整 wikitext，切成章節，逐節計算：

- 章節標題、層級
- 新增/刪除字元數、行數
- 是否空白化
- refs / categories / templates / links / tables 的新增與刪除
- 該節的 added/removed 樣本（1200 字，供人工審計）
- 完整頁面的 numeric features（沿用 `NUMERIC_FEATURES`）

輸出 `data/sections.jsonl`：4,890 筆，約 22 MB。

## 特徵（84 維）

- 48 維既有 numeric features：delta、大小、匿名/臨時、tags、摘要、時間、規則訊號等
- 36 維章節／維護特徵：
  - `section_count_old/new`
  - `section_changed_count/ratio`
  - `section_lead_changed`
  - `section_blanked_count`
  - `section_added_chars/removed_chars`
  - `section_max_added/removed`
  - `section_max_removed_ratio`
  - `section_heading_added/removed`
  - `section_refs_*`、`section_categories_*`、`section_templates_*`、`section_links_*`、`section_tables_*`

## 模型

`HistGradientBoostingClassifier`：

- 108 棵樹（early stopping）
- learning rate 0.05
- 31 leaves
- L2 1.0
- sample weight 依類別/來源調整

## 結果（發現時間洩漏，勿部署）

同一時間切分（train 3,095 / val 545 / test 1,125）：

| 模型 | test P | test R | test AP | FP | ready |
|---|---:|---:|---:|---:|---|
| DAN baseline | 1.0000 | 0.6482 | 0.9427 | 0 | true |
| GBDT（含 time 特徵） | 1.0000 | 0.8867 | 0.9730 | 0 | true（但 live 飽和） |
| GBDT（移除 time 特徵） | 0.00 | 0.00 | 0.7761 | 0 | **false** |

- 含 time 特徵的 0.887 recall 是**洩漏假象**：live 全部 0.99；移除 time 後模型失效。
- 門檻用保守下限 0.85；validation 上 P=1.0、R=0.9237。
- **目前不部署 GBDT**；預設 `config/config.toml` 已切回 DAN。

## 用法

```bash
# 1. 建章節資料（已附 data/sections.jsonl）
python -m tools.build_sections --data data/dataset.jsonl \
  --out data/sections.jsonl --workers 8

# 2. 訓練 GBDT（需要 scikit-learn）
.venv-gbdt/bin/python -m tools.train_gbdt \
  --data data/sections.jsonl --out artifacts_gbdt \
  --test-after 2026-11-05T00:00:00Z

# 3. 切換 daemon 到 GBDT
cp config/gbdt.toml config/config.toml
python -m vandalbot.daemon --config config/config.toml --check
```

`config/gbdt.toml` 只是把 `[model] kind = "gbdt"`；其他 policy/auth 設定與 `config.toml` 相同。

## 限制

- GBDT 的特徵是人工設計的；它比 DAN 更依賴章節解析品質。
- 完整章節記錄包含 wikitext 樣本，資料集較大（22 MB）；不要公開含個資/誹謗的 sample。
- 門檻 0.85 是保守下限；換資料集/時間仍要重跑 validation 與 test。
- 目前 daemon 已支援 `kind="gbdt"`；`tools/score_diff` 也會依 `kind` 選模型。
- **Live 短頁/重定向仍可能飽和**：已加 runtime gate（信任群組 pre-filter、redirect skip、maintenance comment review、short-page review），但模型本身還需要更多短頁 hard negatives。
- `tools/add_hard_negative.py` 可把誤判 revid 加回訓練：

```bash
python -m tools.add_hard_negative --revid 95582737 95583421 \
  --data data/sections.jsonl --out data/sections_hard.jsonl
.venv-gbdt/bin/python -m tools.train_gbdt --data data/sections_hard.jsonl --out artifacts_gbdt
```
- 依賴 `scikit-learn`/`joblib`；Toolforge setup 會安裝。


## 如何讓 GBDT 真的可用（修復計畫）

### 已做

1. 排除時間特徵（`hour_sin/hour_cos/weekend`）— 已寫入 `tools/train_gbdt.py`
2. 加入文字特徵（300 個 class log-odds token，`txt:` 前綴）— 已寫入 train + runtime
3. Hard negative / temp negative 強制進訓練，不進 test

### 已重跑：時間平衡 negatives

| 步驟 | 結果 |
|---|---|
| `tools/build_time_balanced.py`（每小時 4 筆、10 天） | 960 筆 → 959 筆有 diff |
| `tools/build_sections.py` | 已轉章節特徵 |
| 合併 `data/sections_tb.jsonl` | 5,844 筆（4,885 原 + 959 時間平衡） |
| 重訓 `artifacts_gbdt_tb/` | test AP **0.7856**、P 0.972、R 0.251、`ready=false` |

**結論：時間平衡 negatives 修掉了飽和，但 GBDT 的 ranking 仍然遠弱於 DAN（AP 0.786 vs 0.943）。** 章節特徵＋300 個文字 token 不足以支撐。

下一步若要繼續：

- 用 5–10 倍時間平衡 negatives，並加上全部訓練資料的 5 折 CV；
- 或改成 stack：DAN 分數＋章節特徵＋文字特徵一起餵給 GBDT。

### 驗證標準（未達標就不要部署 GBDT）

1. validation precision ≥ 0.99 且 recall ≥ 0.5
2. 同一個 live window 內，GBDT 分數不是幾乎全部 ≥ 0.95
3. `artifact_gbdt/metrics.json` 的 `ready=true`
4. 人工抽查 30 筆 would-revert，誤判 ≤ 1

若時間平衡資料加入後 AP 仍在 0.8 以下，代表章節特徵本身不足，應改成「章節刪減＋文字特徵＋DAN 分數」的 stack，而不是單獨用 GBDT。


## Stack 實驗（DAN logit + GBDT）

已加 `--stack-dan`：把 DAN 的 raw logit 當成 GBDT 的一個特徵。

```bash
.venv-gbdt/bin/python -m tools.train_gbdt \
  --data data/sections_patroller.jsonl --out artifacts_gbdt_stack \
  --stack-dan --test-after 2026-11-05T00:00:00Z
```

結果：

| 模型 | test AP | P @ auto | R @ auto | ready |
|---|---:|---:|---:|---|
| DAN | 0.9427 | 1.0000 | 0.6482 | true |
| GBDT stack（含 patroller positives） | 0.8964 | 0.0000 | 0.0000 | false |

Stack 沒有解決問題：門檻 .995 下沒有命中，AP 仍低於 DAN。**不要部署 stack。**

## 追加巡查員資料

已收：

- YanMung：38 筆
- Kenny023：2,799 筆
- Jimmy Chan23：482 筆
- `User:Ghostingb`：1,606 筆（另有 155 筆內容不可得）

`data/dataset_ghostingb.jsonl` 6,496 筆；已轉成 `data/ghostingb_sections.jsonl`。  
合併 `data/sections_patroller_ghostingb.jsonl` 共 9,819 筆，重新訓練 stack：

| 模型 | test AP | P @ auto | R @ auto | ready |
|---|---:|---:|---:|---|
| DAN | 0.9427 | 1.0000 | 0.6482 | true |
| GBDT stack + Ghostingb | 0.8977 | 0.0000 | 0.0000 | false |

仍然不能用，預設維持 DAN。


## 巡查員 hard negatives（8 位管理員/巡查員）

已收集以下帳號的**自己**清理/回退編輯作為 hard negative（label=0，weight=5）：

Shizhao、Manchiu、臺灣象象、ATannedBurger、Tigerzeng、KirkLU、WhitePhosphorus、Bluedeck

- 每位取 300 筆，共 2,400 筆
- 成功轉章節特徵：2,346 筆 → `data/patroller_hard_sections.jsonl`
- 合併：`data/sections_patroller_hard.jsonl` **7,235 筆**

重訓 stack：

| 模型 | test AP | P @ auto | R @ auto | ready |
|---|---:|---:|---:|---|
| DAN | 0.9427 | 1.0000 | 0.6482 | true |
| GBDT stack + 巡查員 hard negatives | 0.9216 | 0.0000 | 0.0000 | false |

仍然沒有超過 DAN；hard negatives 有帮助（AP 0.90 → 0.92），但不足以讓 stack 可用。  
runtime 已會跳過這 8 位（sysop），所以這些資料主要用於讓模型學會「類似的高刪減維護編輯」不是破壞。


## 追加：范、RainSun8942 與先前所有巡查員

新增 hard negatives（每位 200 筆；YanMung 只有 74 筆符合）：

溿、XiaoFui、ChemicalCatalyst、Rastinition、LimiEi、就是一隻狐狸、Sakurase、YanMung、Kenny023、Jimmy Chan23、Ghostingb、范、RainSun8942

- 新增 2,370 筆章節特徵
- 與原本 8 位管理員 hard negatives 合併：`data/sections_patroller_hard2.jsonl` **9,600 筆**
- 重訓 stack：test AP **0.9195**、`ready=false`
- 仍未超過 DAN（AP 0.9427），預設維持 DAN
