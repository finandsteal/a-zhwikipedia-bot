# Transformer（實驗）

## 狀態

- 程式已接入 `kind="transformer"`、`config/transformer.toml`、`tools/score_diff.py`
- 但目前的 CPU 訓練結果 **未達標**：1 epoch `hfl/chinese-roberta-wwm-ext` 的 test AP 只有 **0.612**，`ready=false`
- 預設仍是 DAN；不要用這個 Transformer 做自動回退

## 安裝

```bash
python3 -m venv .venv-transformer
.venv-transformer/bin/pip install -r requirements-transformer.txt
```

## 訓練

```bash
.venv-transformer/bin/python -m tools.train_transformer \
  --base hfl/chinese-roberta-wwm-ext \
  --data data/dataset.jsonl \
  --out artifacts_transformer \
  --epochs 3 --batch-size 16 --max-length 192
```

CPU 上 1 epoch 約 12 分鐘；正式訓練建議 GPU。  
若 GPU 不足，可先用 `hfl/rbt6` 或 `--max-length 128`，但 accuracy 會下降。

## 使用

```bash
.venv-transformer/bin/python -m vandalbot.daemon \
  --config config/transformer.toml --check
```

`config/transformer.toml` 只是把 `[model] kind` 改成 `"transformer"`，其他 policy/auth 不變。

## 為什麼還沒換

- 1 epoch AP 0.612、ROC-AUC 0.73，遠低於 DAN 的 AP 0.943
- 需要 3–5 epochs + GPU；以目前 4,890 筆標籤，未必能穩定超過 DAN
- 真正瓶頸仍是標籤（尤其是「正常維護」負樣本）

## 建議

1. 先用標註工具補 300–500 筆「正常維護」負樣本
2. GPU 上 fine-tune 3–5 epochs
3. 與 DAN 在同一個時間切分比較；達 P≥0.99 才切換
4. 現階段不要把 `config/transformer.toml` 當正式設定
