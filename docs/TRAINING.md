# 訓練、評估與重訓

> **2026-12-22 更新：** 本文主要描述最早的 base-distribution 流程（`data/dataset.jsonl`）。目前部署的模型已改用 production-distribution 資料重訓，新增工具：`tools/build_live_dataset.py`、`tools/build_production_dataset.py`、`tools/split_live_data.py`、`tools/split_production_data.py`。目前部署與比較結果見根目錄 `README.md` 的「目前模型表現」與「與 Automoderator 的比較」。
>
> **2026-12-23 更新：** 訓練資料現在加入 `paragraph_context`：以空行切段，保留 diff 所在段落的完整文字，並以 `<DEL>...</DEL>`／`<INS>...</INS>` 標示刪除與新增。DAN 將它放進獨立的 context bag（最多 1,024 tokens），title/comment meta bag 維持 96 tokens；新抓取的資料由 `tools/build_dataset.py` 自動寫入，既有資料可用 `tools/add_paragraph_context.py` 補上。

## 1. 資料來源

### 1.1 正樣本 A：VIP 存檔（高精度、量少）

`tools/collect_vip.py` 抓取 `Wikipedia:当前的破坏/存档/YYYY年M月` 的 wikitext，解析：

- 每個 `== 用戶名 ==` 區段；
- 區段中的 `Special:Diff/<id>`、`diff=<id>` 連結；
- 「处理/處理」行中是否有封禁/鎖定處置；
- 提報理由。

只保留**有處置且附 diff** 的提報。`build_dataset.py` 會再驗證 diff 的作者是否等於提報的用戶名或落在提報的 IP 範圍；不符者丟棄。這一步會濾掉不少「提報用戶但 diff 是傀儡/其他用戶」的案例。

### 1.2 正樣本 B：`mw-reverted`（量大、較吵）

MediaWiki 的 `mw-reverted` change tag 標記「已被回退的修訂」。用

```
list=recentchanges&rctag=mw-reverted&rcnamespace=0&rcshow=!bot
```

抓最近 35 天、排除最近 3 天（讓標籤有時間套用）。這批樣本包含：

- 真正的破壞被回退；
- 內容爭議中被回退的善意編輯；
- 回退後又被恢復的編輯。

因此它的權重低於 VIP（1.0 vs 2.0），且不作為唯一的高精度來源。

### 1.3 負樣本：存活編輯

從最近 3–35 天的 `recentchanges` 隨機抽主命名空間、非 bot 編輯，排除：

- 已在正樣本中的 revid；
- 正樣本用戶的所有編輯（降低「同一破壞者的其他破壞被當成負樣本」）；
- `mw-undo`/`mw-rollback`/`mw-manual-revert`/`mw-reverted` 標籤；
- 摘要符合回退字樣；
- bot。

「存活至少 3 天」是弱標籤：它可能包含尚未被發現的破壞。這是實務上可負擔的近似，也是 ORES 類系統常見的作法。

## 2. 特徵

### 2.1 文字 token

`vandalbot/features.py::tokenize`：

- NFKC、去掉零寬字元；
- URL → `<url>`、email → `<email>`；
- CJK 單字 + CJK bigram（`§` 前綴）；
- ASCII 詞、數字、標點。

核心有三個 bag：added、removed、meta（摘要＋標題）；長度上限 220/220/96。若資料含 `paragraph_context`，模型另開一個 context bag（最多 1,024 tokens），不與 meta 混在一起。沒有 context 資料時仍使用原本的三 bag 架構。

### 2.2 數值特徵（48 維）

- 變更量：`delta_log`、`delta_sign`、新增/刪除字元數與比例；
- 頁面：大小、命名空間、標題長度、是否新頁；
- 編輯者：匿名、臨時帳號、IP、用戶名長度；
- 編輯摘要：長度、空、test、revert；
- 標籤：mobile、visualeditor、twinkle、newcomer、manual-revert；
- 時間：UTC 小時 sin/cos、週末；
- LTA：`lta_match`、`lta_target`（訓練時為 0；執行時由 `LtaMatcher` 填入）；
- 規則：侮辱、威脅、spam、URL、blanking、ref/category/template/heading/table removal、重複字元、全大寫、純數字變更、出生/死亡日期、infobox、過短、綜合風險。

> `lta_match`/`lta_target` 在訓練資料中固定為 0，因此模型不會單靠 LTA 名稱學到捷徑；LTA 只由安全層單獨處理。這是刻意的。

## 3. 切分

- 以修訂時間排序，`--test-after`（預設 `2026-11-01T00:00:00Z`）之後為 test。
- 之前的部分，最後 15% 為 validation，其餘 train。
- 若 test/val 太小，退回 80/10/10 時間切分並警告。
- **vocab 只從 train 建**；numeric scaler 只從 train 擬合；test 完全不參與訓練/校準/門檻選擇。
- split 後印出各集合的正負數與 source 分佈。

## 4. 訓練

- 損失：weighted BCEWithLogits。
- 類別權重：`pos_weight = (n_neg / n_pos) * 1.5`，再乘上每筆 source weight（VIP 2.0）。
- 權重正規化到平均 1，避免學習率隨資料量漂移。
- Adam，lr 1e-3，global-norm clip 5，L2 1e-5，dropout 0.3。
- batch 128，最多 16 epoch，early stopping patience 3，監控 validation AP。
- 只保留 validation AP 最好的參數。

重現性：固定 `--seed`；NumPy 與 Python `random` 都設種子。不同 CPU/BLAS 可能有些微差異，但門檻會重新選，不應依賴小數點後很多位。

## 5. 校準與門檻

1. 用 validation logits fit Platt scaling（阻尼 Newton）。
2. 在 validation 上選 auto threshold：
   - 候選 = 所有出現過的分數；
   - 要求 precision ≥ `target_precision`（0.99）且 recall ≥ `min_recall`（0.10）；
   - 選**最低**門檻（recall 最大）。
3. review threshold：precision ≥ 0.90 且 recall ≥ 0.20 的最低門檻；失敗則 0.5。
4. 在 test 上檢查 auto 門檻的 precision/recall；`ready` 需 test precision ≥ target、recall ≥ min_recall、test positives ≥ 20。
5. 若 `ready=false`，daemon 預設不自動回退。

> 選 0.99 precision 不是因為它是魔法數字，而是因為自動回退的假陽性成本高。你可以調低 `target_precision` 做研究，但不建議在未經社群同意的正式運行中這樣做。

## 6. 評估指標

- **AP**（average precision）：整體 ranking 品質，對類別不平衡比 accuracy 有意義。
- **ROC-AUC**：ranking 的另一個視角；不平衡時可能過度樂觀。
- **Precision/Recall/F1 @ auto**：實際部署門檻。
- **FPR**：負樣本中被誤判的比例。
- **ECE/Brier**：機率校準；分數 0.99 是否真的約 99% 是破壞。
- **test VIP / test reverted**：分開看高精度與高噪音來源，避免 `mw-reverted` 的量大掩蓋 VIP 表現。

## 7. 重訓流程

```bash
make vip          # 可選：更新 VIP 存檔
make dataset      # 可續傳；--refresh 可重建
make train
make check
```

建議每 4–8 週重訓，或當以下任一發生時：

- 每月 would-revert 的人工 precision 低於目標；
- 出現新的 LTA 模式/大量新帳號；
- 維基百科界面、標籤、方針有重大變化；
- 模型分數分佈明顯漂移（dashboard 的 review/revert 比例異常）。

重訓後**不要直接放寬門檻**；先跑 shadow，對比新舊模型在同一批 recentchanges 上的差異。

## 8. 6 模型 ensemble（部署預設）

單一 seed 的 precision 有抽樣運氣成分，因此部署使用六個 DAN 模型的機率平均：baseline、seed 1/2/3，以及兩個多樣性成員（`min_count=4`、`lr=0.002`）。

```bash
# 1. 用同一份資料、不同 seed 訓練（baseline 也放在 ensemble 內）
python -m tools.train --data data/dataset.jsonl --out artifacts/ensemble/base \
  --test-after 2026-11-05T00:00:00Z --seed 20261114
python -m tools.train --data data/dataset.jsonl --out artifacts/ensemble/seed1 \
  --test-after 2026-11-05T00:00:00Z --seed 1
python -m tools.train --data data/dataset.jsonl --out artifacts/ensemble/seed2 \
  --test-after 2026-11-05T00:00:00Z --seed 2
python -m tools.train --data data/dataset.jsonl --out artifacts/ensemble/seed3 \
  --test-after 2026-11-05T00:00:00Z --seed 3
python -m tools.train --data data/dataset.jsonl --out artifacts/ensemble/min4 \
  --test-after 2026-11-05T00:00:00Z --seed 20261114 --min-count 4
python -m tools.train --data data/dataset.jsonl --out artifacts/ensemble/lr \
  --test-after 2026-11-05T00:00:00Z --seed 20261114 --lr 0.002

# 2. 產生 manifest、ensemble 門檻與 metrics
make ensemble
```

`tools/build_ensemble.py` 會驗證每個成員的 calibration、在 validation 上選門檻，並要求 VIP holdout 也達到 precision 目標；`make ensemble` 使用 `--target-precision 0.995` 作安全邊際，test 只用於最後報告。設定 `config/config.toml`：

```toml
[model]
kind = "ensemble"
ensemble_dir = "artifacts/ensemble"
```

### 每月誤判回饋重訓

`config/config.toml` 的 `[feedback]` 控制：

- `talk_page`：錯誤回報所在的討論頁
- `yes_template` / `no_template`：`template:yes` 是「誤報確定」，`template:no` 是「並非誤報」
- `yes_label` / `no_label`：預設 `good` / `bad`（即 `yes` → label 0，`no` → label 1）
- `allowed_groups`：只有這些群組的使用者加上的標記才算數（預設 `extendedconfirmed`、`sysop`）
- `label_weight`：回饋標籤在訓練中的權重
- `auto_live_enabled`：人工回饋不足時，是否從 live A/B 紀錄補充標籤（預設 true）
- `auto_live_days` / `auto_live_min_age_days`：納入最近幾天、成熟幾天的 live 紀錄（預設 45 / 2）
- `auto_live_max_positives` / `auto_live_max_negatives` / `auto_live_negative_ratio`：自動標籤的正負樣本上限與比例（預設 500 / 2000 / 4）
- `auto_live_weight`：自動標籤的訓練權重，可調低以減少 `mw-reverted` 雜訊
- `target_precision`：新 ensemble 必須達到的 precision（預設 0.995）
- `retrain_train_dataset` / `retrain_val_dataset` / `retrain_test_dataset`：production split 的 train/validation/test（預設 `data/splits_ctx_big/train.jsonl`、`val_prod.jsonl`、`test_prod.jsonl`）
- `min_recall`：重訓候選在 validation 上至少需要的 recall（預設 0.005；對應目前 operator-ready 的 operating point）
- `preserve_auto_threshold`：重訓時沿用目前部署模型的 `auto` threshold（預設 true）
- `[ab_test].candidate_dir`：待 live A/B 的候選模型目錄（預設 `artifacts/.ensemble_candidate`）
- `candidate_min_observation_days` / `candidate_max_observation_days`：候選至少/最多 shadow 觀察天數（預設 7 / 60）
- `candidate_min_label_age_days`：live 標籤成熟天數（預設 2）
- `candidate_min_rows` / `candidate_min_positives`：live A/B 最少樣本數（預設 100 / 10）
- `candidate_min_improvement` / `candidate_auc_tolerance`：候選 live AP 最低提升與 AUC 容忍退步
- `archive_dir` / `rejected_archive_dir`：通過與未通過月份檢查的封存目錄
- `month_min_improvement`：單一月份增加了多少 validation AP 才納入訓練（預設 0.0005）
- `min_improvement`：validation AP 至少要提升多少才會晉升（預設 0.001）
- `promotion_tolerance`：test precision/AP/recall 允許的波動，避免每月因雜訊亂換模型

手動執行：

```bash
make feedback   # 只收集標記 → data/feedback_labels.jsonl
make retrain    # 收標記 + 重訓 + 安全晉升
```

Toolforge 的 `monthly-retrain` 排程 job 每月執行 `toolforge/run-retrain.sh`。結果會寫入
`reports/retrain.json` 與 `reports/retrain_history.jsonl`。通過離線門檻的候選會先放到
`artifacts/.ensemble_candidate/`，由 daemon 做 live shadow A/B；daily `candidate-evaluator`
（或下一次 monthly run）通過評估才替換 `artifacts/ensemble/`，並由 daemon 熱載入。

月份封存：`monthly_retrain.py` 依 `tagged_at` 分月，對每個月份訓練一個 probe 模型（單一 seed，
只在 validation 上比較 AP，test 不參與月份選擇）。逐步接受能讓 validation AP 至少提升
`month_min_improvement` 的月份；接受的月份寫入 `data/feedback/YYYY-MM.jsonl`，其餘寫入
`data/feedback_rejected/YYYY-MM.jsonl`，並在 `data/feedback/status.json` 記錄每個月的決定。
最終 6 成員 ensemble 只使用 production `train` + 被接受的月份；validation/test 固定使用
`val_prod` / `test_prod`。回饋標籤若落在 validation/test，會從訓練中排除，避免把留出資料
洩漏進訓練。候選模型沿用目前部署的 `auto` threshold，並以 `target_precision` 與
`min_recall` 判斷 ready。

目前設定 `min_recall = 0.005`、`preserve_auto_threshold = true`；現行模型在
`auto=0.95` 的 validation recall 約 0.0057。若把 `min_recall` 調回 0.10，候選模型會因
recall 不足而無法自動晉升。

候選 live A/B 使用 `mw-reverted` tag 作標籤，等修訂成熟後才納入比較；結果寫入
`reports/candidate_live_ab.json`。這不是隨機把編輯分派給兩個模型的 action A/B，而是同一批
live 候選的配對 shadow 比較；現行模型仍是唯一會動作的模型。

## 人工回饋不足時的自動標籤

即使討論頁長期沒有新的 `/yes`、`/no`，`monthly_retrain.py` 仍可用 live shadow A/B 的候選流
補充訓練資料。它讀取 `reports/ab_shadow.jsonl` 最近 `auto_live_days` 天的紀錄，排除
`primary_action` 為 `revert`／`rollback` 的編輯（避免 bot 用自己的回退訓練自己），再只保留
成熟 `auto_live_min_age_days` 天、主命名空間的修訂，並以修訂上的 `mw-reverted` tag 作為標籤
（有 tag = `bad`，沒有 = `good`）。取樣上限由 `auto_live_max_positives`、
`auto_live_max_negatives` 與 `auto_live_negative_ratio` 控制；每筆自動標籤的
`source` 為 `auto_live`、權重為 `auto_live_weight`。

自動標籤會和人工標籤合併，同一修訂以 `tagged_at` 較晚者為準；人工回報通常在編輯之後，因此
會保留人工標籤。自動標籤若少於 `min_feedback_labels` 或沒有任何成熟正樣本，該輪就不會重訓。
通過與否仍由月份 validation gating、離線 `update_check` 與 live A/B 決定，並不會繞過任何
既有安全檢查。`mw-reverted` 只是代理標籤，可能包含正確回退或社群對其他問題的處理，品質低於
人工標籤；因此預設可調低 `auto_live_weight`。

`vandalbot/update_check.py` 的規則是：新模型 validation AP 必須比現行模型高至少
`min_improvement`，test precision 必須 ≥ `target_precision`，且 test precision/AP/recall
不得比現行模型低超過 `promotion_tolerance`。可用 `python -m tools.check_update
--candidate <metrics.json> --current <metrics.json>` 手動比較。

## 9. 常見問題

**Q: 為什麼 validation AP 不錯，test precision 卻不到 0.99？**

A: 時間漂移、標籤噪音、test 的正樣本太少，或 `mw-reverted` 的分佈改變。看 `test_vip` 與 `test_reverted` 分開的數字；若 VIP 很好但 reverted 很差，代表模型學到「會被回退」而不是「破壞」。

**Q: 可以只用 VIP 資料訓練嗎？**

A: 可以，但只有約 100 多筆 diff，模型會嚴重過擬合。建議 VIP 作高權重正樣本，`mw-reverted` 作擴增，並用 VIP 做 early stopping/門檻檢查。

**Q: 為什麼不用 transformer/BERT？**

A: 目標是 CPU-only、可審計、依賴少。字元 bag + 數值特徵在這個任務上已能提供可用的 ranking；更大的模型需要 GPU、更多資料與更複雜的部署，且不一定解決標籤噪音。

**Q: 如何處理繁簡？**

A: 目前靠字元模型自然吸收；若要加強，可在 `tokenize` 前加 OpenCC 正規化，並重訓。注意轉換可能改變專有名詞，需評估。
