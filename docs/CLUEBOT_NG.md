# 複製 ClueBot NG 的「架構」，不是複製它的原始碼

ClueBot NG 是英文維基百科的反破壞機器人。它的價值不只在「回退」，而在整套流程：

1. 以機器學習為核心，而不是黑名單；
2. 貝氏分類器（詞、片語）＋ 神經網路；
3. 用**目標 false positive rate** 反推門檻，而不是人手選 0.5；
4. 嚴格的使用者白名單、編輯次數、1RR、排除合規（`{{bots}}`）；
5. 自動回退＋警告＋誤報處理；
6. 管理員可透過 on-wiki `Run` 頁面緊急關閉。

本專案照這個架構做了中文維基版本，但**沒有直接複製 ClueBot NG 的 C/C++/PHP 原始碼**：一來語言與資料不同，二來直接 fork 它對中文維基沒有幫助。我們複製的是行為與演算法概念。

## 已對應的功能

| ClueBot NG | 本專案 |
|---|---|
| 貝氏詞/片語分類器 | `vandalbot/cluebot.py::NaiveBayesModel`（CJK 字元＋bigram） |
| 神經網路 | `vandalbot/model.py::DANModel` |
| 貝氏分數餵進 ANN | `LogisticStack`（DAN logit + NB score） |
| 目標 FPR 選門檻 | `threshold_at_fpr()`，預設 0.1% / 0.25% |
| 自動回退 | `vandalbot/actions.py::Executor._revert()` |
| 警告模板 | `warn_templates` 1–4 級階梯 |
| 使用者/頁面白名單 | `whitelist_users` / `whitelist_pages` |
| 編輯次數/警告比例 | `DecisionEngine.edit_count_filter`：>50 edits 且 warning ratio <0.1 → review |
| 冷卻/1RR | `per_user_cooldown` / `per_page_cooldown`（簡化版） |
| 排除合規 | `{{bots}}` / `{{nobots}}` |
| 緊急關閉 | 本地 `STOP` 檔＋on-wiki `run_page`（內容 False/0/no/off） |
| 誤報處理 | 授權使用者於討論頁標記 `/yes` 後，若 bot 回退仍是最新版本，自動撤銷該次回退；`/no` 只用於訓練 |
| 即時 RC | EventStreams 作 wakeup；`recentchanges` 仍是標籤與修訂資料的權威來源，連線失敗時 fallback 輪詢 |

> `edit_count_filter` 的 warning 數目前來自本機 `Store` 記錄的警告；若要完全對齊 ClueBot NG，還需要把社群/其他 bot 留在使用者討論頁的警告納入統計。

## 貝氏＋神經網路的實測

在 baseline 的 train/val/test 切分上：

| 方法 | FPR 目標 | test P | test R | FP |
|---|---:|---:|---:|---:|
| DAN（目前模型） | 0.1% | **1.0000** | **0.5880** | 0 |
| Naive Bayes 單獨 | 0.1% | 0.8500 | 0.0410 | 3 |
| DAN + NB stack | 0.1% | **1.0000** | 0.5831 | 0 |

- 我們的中文 NB 單獨表現很差（recall 0.041）：字元/bigram 的貝氏分數在中文短編輯上不夠穩定，且 val 的 FPR 門檻被推到 0.9995。
- Stack 沒有超過 DAN；目前 DAN 已經足夠，NB 只在 ensemble/review 有潛力。
- ClueBot NG 官方統計在 0.1% FPR 下 catch rate 約 **40%**；我們在相同 FPR 下 test catch rate 約 **58.8%**。但測試集分佈不同，不能直接說「贏過 ClueBot NG」。

## 新增的 ClueBot 風格設定

```toml
[policy]
warn = true
warn_mode = "template"
warn_templates = [
  "{{subst:uw-vandalism1|%s}}",
  "{{subst:uw-vandalism2|%s}}",
  "{{subst:uw-vandalism3|%s}}",
  "{{subst:uw-vandalism4|%s}}",
]
revert_summary = "回退疑似破壞性編輯（模型分數 {score:.3f}）；如為誤判請回退並通知 [[User:{bot}]]。"
run_page = "User:BSROrMaybeBot/Run"
```

- `run_page` 內容為 `False`/`0`/`no`/`off` 時，daemon 在下一次檢查（最多 10 個 poll）停止。
- `warn_templates` 會依該用戶 30 天內警告次數升級；沒有設定時退回 `warn_template`。
- 這些都是**預設關閉**；要開啟前先完成 BRFA trial。

## 尚未複製的部分

- 直接以 EventStreams event 評分（目前只作 wakeup，實際仍抓 recentchanges）。
- 資料集審核介面（ClueBot NG 有獨立的 review tool）。
- ClueBot NG 的 C/C++ 核心與其訓練資料。

## 結論

「ClueBot NG 風格」的核心已經補上：**貝氏＋神經網路＋FPR 門檻＋警告階梯＋on-wiki 緊急關閉＋排除合規**。  
但這仍然是一個 **shadow/review-first** 的系統；要像 ClueBot NG 一樣全自動回退，還需要 BRFA、trial、更多人工標註與即時 feed。

## 檔案

- `vandalbot/cluebot.py`：Naive Bayes、logistic stack、FPR 門檻
- `tools/cluebot_eval.py`：訓練/評估
- `artifacts/cluebot_metrics.json`：完整數字
- `artifacts/cluebot_nb.json`：NB 模型
