# 「有史以來所有壞編輯」實驗

日期：2026-11-14  
目的：盡可能把歷史上可取得的「被回退／被提報」編輯放進訓練，而不是只抽樣 1,800 筆。

## 1. 先說限制

維基百科沒有全域的「壞編輯」標籤。可取得的是：

- `mw-reverted` change tag：只保留最近約 90 天的最近更改，且包含內容爭議下的善意回退；
- VIP 存檔：2005 年至今的提報頁，但只有部分條目附 diff，且早期格式與現在不同；
- 一般編輯：沒有「好／壞」標籤，只能做弱負樣本。

所以「所有歷史」在這份實驗裡的定義是：**所有可從 VIP 存檔與 90 天 `mw-reverted` 取得的 diff**，不是全站每一筆歷史修訂。

## 2. 收集結果

### VIP 全歷史（2005–2026）

- 月/季/年存檔：42,915 筆提報
- 有「已封禁/鎖定」處置且附 diff：2,605 筆提報
- 唯一 diff：5,909 筆
- 通過作者驗證：**1,401 筆**（其餘多為提報用戶與 diff 作者不符，或內容不可得）
- 2005–2013 的年度/季度頁另外解析到 3,283 筆提報、175 筆有 diff，但舊格式的 diff/作者對不上，**驗證成功 0 筆**，未納入。

### 90 天 `mw-reverted`

- 5,254 筆（不再抽樣）

### 負樣本

- 從 90 天窗口抽 5,000 筆主命名空間、非 bot、非反破壞標籤、摘要非回退的編輯。

### 合併

`data/dataset_all_bad.jsonl`：

| 項目 | 數量 |
|---|---:|
| rows | 10,823 |
| positives | 6,369 |
| VIP positives | 1,257 |
| reverted positives | 5,112 |
| negatives | 4,454 |

切分：train 6,788 / val 1,197 / test 2,587。

## 3. 模型 A：全部歷史 + 90 天負樣本

`artifacts_all_bad/`

| 指標 | 數值 |
|---|---:|
| test AP | 0.9419 |
| test P @ auto (0.9491) | 0.9853 |
| test R @ auto | 0.6314 |
| VIP holdout P | 0.9409 |
| VIP holdout R | 0.7610 |
| ready | false |

### 嚴重問題：負樣本分佈漂移

把同一個模型放到**原本 baseline 的乾淨 holdout**（415 正 + 710 負）上：

| 模型 | AP | P | R | FP |
|---|---:|---:|---:|---:|
| baseline | 0.9427 | **1.0000** | 0.6482 | 0 |
| all_bad | 0.4832 | 0.3280 | 0.6410 | 545 |

`all_bad` 把大量 baseline 的乾淨負樣本判成正樣本。原因是它的負樣本來自 90 天不同時間段，模型學到的是那個窗口的編輯分佈，而不是穩定的「善意」特徵；同時 90 天負樣本裡混入了尚未被標記的破壞。**這個模型不可用。**

## 4. 模型 B：全部正樣本 + baseline 負樣本

為了只測試「更多正樣本」的效果，把 `all_bad` 的 6,369 筆正樣本與 baseline 的 2,490 筆負樣本合併：

`data/dataset_allpos_baseneg.jsonl`（8,858 筆，train 5,630 / val 993 / test 1,984）。

`artifacts_allpos_baseneg/`：

| 指標 | 數值 |
|---|---:|
| test AP | 0.9770 |
| test P @ auto (0.8014) | 0.9889 |
| test R @ auto | 0.7710 |
| VIP holdout P | 0.9491 |
| VIP holdout R | 0.8167 |
| ready | false |

在**乾淨 baseline holdout** 上：

| 門檻 | P | R | FP |
|---|---:|---:|---:|
| 0.80 | 0.9665 | 0.7639 | 11 |
| 0.90 | 0.9862 | 0.6867 | 4 |
| **0.95** | **1.0000** | **0.6241** | **0** |
| 0.97 | 1.0000 | 0.5084 | 0 |

baseline 在 auto 0.8897 是 P 1.0 / R 0.6482。  
也就是說：把所有歷史正樣本加進來，在相同 precision 下 recall 沒有超過 baseline；在低門檻可換到更高 recall，但 precision 掉到 0.99 以下。

## 5. 結論

1. **「所有歷史」不等於「所有壞編輯」**：能抓到的標籤仍然主要是 `mw-reverted` 與 VIP，這兩者都有噪音。
2. **更多資料沒有自動帶來更好的高精度模型**：`all_bad` 在自己的測試集上好看，但在乾淨 holdout 上崩潰（P 0.328），是典型的負樣本分佈漂移。
3. **時間匹配的負樣本很重要**：`allpos_baseneg` 的表現接近 baseline，但仍未超過；`ready=false`。
4. 目前預設仍是 `artifacts/` baseline；不建議把 `artifacts_all_bad/` 或 `artifacts_allpos_baseneg/` 用於自動回退。
5. 若真的要往「全歷史」走，下一步不是再抓更多 `mw-reverted`，而是：
   - 人工標註／清理一批跨年代的「破壞 vs 善意」；
   - 用時間匹配、頁面/用戶分組的負樣本；
   - 先做 ranking/ensemble，再用高門檻 + 人工複核。

## 6. 重現

```bash
python -m tools.collect_vip --start 2005-01 --end 2026-11
python -m tools.build_dataset --days 90 --max-pos 100000 --negatives 5000 \
  --workers 8 --refresh --out data/dataset_all_bad.jsonl
python -m tools.train --data data/dataset_all_bad.jsonl --out artifacts_all_bad \
  --test-after 2026-11-05T00:00:00Z
python -m tools.compare_models --data data/dataset_all_bad.jsonl \
  --variant-artifacts artifacts_all_bad --out artifacts/compare_all_bad.json
```
