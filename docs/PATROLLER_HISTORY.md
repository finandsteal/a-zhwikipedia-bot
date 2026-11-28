# 用巡查員的 revert / rollback 歷史訓練

日期：2026-11-14  
使用者：溿、XiaoFui、ChemicalCatalyst、Rastinition、LimiEi、就是一隻狐狸、Sakurase

## 1. 方法

對每位使用者抓 `list=usercontribs`（主命名空間、全部貢獻），把符合以下任一條件的編輯視為 revert/rollback：

- change tag：`mw-rollback`、`mw-undo`、`mw-manual-revert`
- 編輯摘要：回退、撤銷、撤销、还原、還原、rv、revert、rollback、undo

對每一筆 revert，取其 **parent revision** 作正樣本（被回退的編輯），來源標記為
`patroller_revert:<使用者>`，權重 2.0。排除：

- parent 是自己（自我回退）
- parent 已在 baseline 為正樣本
- parent 在 baseline 為負樣本（衝突；只記錄，不強行改標籤）

負樣本沿用 baseline 的 2,490 筆時間匹配隨機編輯，避免全歷史實驗出現的負樣本分佈漂移。

## 2. 收集量

| 使用者 | 原始 revert-like | 本次使用 |
|---|---:|---:|
| 溿 | 549 | 549 |
| XiaoFui | 174 | 174 |
| ChemicalCatalyst | 1,107 | 1,107 |
| Rastinition | 30,703 | 5,000（最近） |
| LimiEi | 312 | 312 |
| 就是一隻狐狸 | 217 | 217 |
| Sakurase | 6,608 | 5,000（最近） |

- 原始唯一 parent：39,670
- 本次候選：12,359
- 成功取得 diff：11,413（另移除 221 筆自我回退）
- 合併 baseline 後：`data/dataset_patroller.jsonl` **16,303 筆**
- 只保留最近 60 天的巡查員正樣本 + baseline：`data/dataset_patroller_recent.jsonl` **7,251 筆**

> Rastinition / Sakurase 的歷史量太大（合計 37k），一次抓完會讓正負比嚴重失衡，也會讓訓練/內容抓取變成數小時；因此各取最近 5,000 筆。其餘五位全量使用。

## 3. 結果

### 3.1 全部巡查員歷史 + baseline

`artifacts_patroller/`

| 測試集 | P | R | AP | FP |
|---|---:|---:|---:|---:|
| 乾淨 baseline holdout | 0.9630 | 0.3759 | 0.8814 | 6 |
| 巡查員 holdout | 0.9796 | 0.3707 | 0.9412 | 6 |

太大量、跨年代的正樣本把模型拉向「巡查員會回退的風格」，clean precision/recall 都下降，`ready=false`。不建議。

### 3.2 最近 60 天巡查員歷史 + baseline

`artifacts_patroller_recent/`

| 測試集 | P | R | AP | FP |
|---|---:|---:|---:|---:|
| 乾淨 baseline holdout | **0.9924** | 0.6265 | 0.9320 | 2 |
| 巡查員 holdout | **0.9960** | **0.6345** | 0.9650 | 2 |

- baseline 在同樣的乾淨 holdout 是 P **1.0000** / R 0.6482。
- baseline 在巡查員 holdout 是 P **1.0000** / R 0.6023。
- 也就是說：最近 60 天巡查員資料在巡查員 holdout 上 recall +3.2 個百分點，但 clean holdout recall -2.2 個百分點；precision 由 1.0 降到 0.992–0.997，`ready=false`。

固定門檻（乾淨 holdout）：

| 門檻 | P | R | FP |
|---|---:|---:|---:|
| 0.80 | 0.9862 | **0.6867** | 4 |
| 0.85 | 0.9925 | 0.6410 | 2 |
| 0.90 | 0.9921 | 0.6072 | 2 |
| 0.95 | 0.9880 | 0.3976 | 2 |
| baseline auto 0.8897 | **1.0000** | **0.6482** | 0 |

## 4. 結論

1. 巡查員歷史是**有用的 high-recall 訊號**，特別是最近 60 天；但不能直接取代 baseline 的高精度模型。
2. 全部 39,670 筆歷史一次倒進去會造成分佈漂移與嚴重不平衡；`patroller_all` 在乾淨 holdout 的 recall 只有 0.376，比 baseline 更差。
3. 建議用法：
   - 把 `patroller_recent` 當 **review 優先級** 或 ensemble 的一員；它的價值在低門檻 recall（0.80 時 R≈0.687），不是高精度自動回退；
   - 不要用 `patroller_all` 做自動回退；
   - 若要上線，使用 baseline + patroller_recent 的機率平均，並在 validation 重選門檻；
   - 先人工抽查 100 筆巡查員 holdout，確認「巡查員回退 = 破壞」的比例。
4. 巡查員也會在內容爭議/編輯戰中使用 rollback；這些標籤不是絕對真理。

## 5. 重現

```bash
python -m tools.build_patroller_dataset \
  --users 溿 XiaoFui ChemicalCatalyst Rastinition LimiEi 就是一隻狐狸 Sakurase \
  --max-per-user 5000 --workers 8
python -m tools.train --data data/dataset_patroller.jsonl \
  --out artifacts_patroller --test-after 2026-11-05T00:00:00Z
# recent-60d variant is built by filtering patroller rows; see data/dataset_patroller_recent.jsonl
python -m tools.train --data data/dataset_patroller_recent.jsonl \
  --out artifacts_patroller_recent --test-after 2026-11-05T00:00:00Z
```
