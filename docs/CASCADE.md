# Cascade 與乾淨資料策略

## 原則

1. **先規則、後模型**：便宜且可解釋的檢查先淘汰明顯安全編輯。
2. **只訓練 35 天窗口**：不把多年歷史的 `mw-reverted` 全部塞進訓練；舊資料的灰色地帶會讓 precision 崩掉。
3. **特徵針對誤判**：繁簡轉換、空白/標點、ref 內容、模板空白，而不是一直加特徵。
4. **高 precision 優先**：auto-revert 門檻寧可高，模糊案例進 review。

## Cascade 階段

### Stage 0：模型前規則（`vandalbot/cascade.py`）

- trusted groups：`bot`、`autoconfirmed`、`extendedconfirmed`、`autoreviewer`、`patroller`、`rollbacker`、`sysop`
- 新頁面是 `#REDIRECT` / `#重定向` → skip
- 繁簡轉換、空白、標點、模板空白造成的「無實質內容變更」→ skip
- ref 內容改變**不**跳過（避免漏掉引用破壞）

### Stage 1：DAN

只使用 `artifacts/` 的 35 天模型；GBDT / Transformer / 大歷史資料集只作研究，不進預設。

### Stage 2：review

低於 auto 門檻、維護摘要、短頁大量刪減、群組未知 → review，不自動回退。

## 設定

```toml
[cascade]
enabled = true
skip_format = true
skip_redirect = true
```

## 已知限制

- OpenCC 只做字面轉換；語意等價但用詞不同的改寫不會被 Stage 0 捕捉。
- 格式破壞（例如把表格用 `|` 改壞）仍可能被當成「只有標點變更」；這類案例要靠 review 與後續 hard negative。
- 35 天窗口的 recall 較低，但 precision 較穩；要提升 recall 應先補人工標註，而不是加歷史正樣本。
