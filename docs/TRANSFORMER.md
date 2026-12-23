# Transformer（CUDA 實驗；暫不部署）

## 狀態

- 程式已接入 `kind="transformer"`、`config/transformer.toml`、`tools/score_diff.py`
- 2026-12-22 已用本機 CUDA（RTX 3070 Ti）微調 `hfl/chinese-roberta-wwm-ext` 3 epochs，訓練資料為 22,146 筆 production-like rows。
- 2026-12-16 production holdout：AP 0.3712、ROC-AUC 0.7411；2026-12-17：AP 0.3517、AUC 0.6736；live 2026-12-21–22：AP 0.1507、AUC 0.6991。
- 與 4-DAN ensemble 50/50 混合後：2026-12-16 AP 0.4278 / AUC 0.7882、2026-12-17 AP 0.4114、live AP 0.1567。
- 2026-12-23 起，Transformer 的訓練與推論輸入已改用 `paragraph_context`（變更段落與 `<DEL>/<INS>` 標記，預設 `--max-length 512`）；上面是舊輸入格式的結果，尚未用新格式重跑。
- 預設仍是 CPU-friendly 的 DAN ensemble；不要用這個 Transformer 做自動回退

## 安裝

```bash
python3 -m venv .venv-transformer
.venv-transformer/bin/pip install -r requirements-transformer.txt
```

## 訓練

```bash
.venv-transformer/bin/python -m tools.train_transformer \
  --base hfl/chinese-roberta-wwm-ext \
  --train-data data/splits_prod_big/train_hist.jsonl \
  --val-data data/splits_prod_big/val_prod.jsonl \
  --test-data data/splits_prod_big/test_prod.jsonl \
  --out artifacts_transformer_big \
  --epochs 3 --batch-size 16 --max-length 192
```

`tools/train_transformer.py` 會自動使用 CUDA（`--cpu` 可強制 CPU）。這次 22,146 筆訓練資料、3 epochs 在本機 GPU 約 21 分鐘（舊輸入格式、`--max-length 192`）。若要使用新的變更段落 context，先以 `tools/add_paragraph_context.py` 補上訓練/驗證/測試資料，並用預設 `--max-length 512`（或更高）。
舊版 `hfl/chinese-roberta-wwm-ext` checkpoint 是舊 pickle 格式，PyTorch 新版預設 `weights_only=True` 會拒載；本機曾先以 `weights_only=False` 載入後轉為 safetensors，再進行訓練。

## 使用

```bash
.venv-transformer/bin/python -m vandalbot.daemon \
  --config config/transformer.toml --check
```

`config/transformer.toml` 只是把 `[model] kind` 改成 `"transformer"`，其他 policy/auth 不變。

## 為什麼還沒換

- 單獨 Transformer 在 production holdout 的 AP（0.3712）仍低於前版 4-DAN ensemble（0.4272）；新 context-bag ensemble 已到 0.4584，且尚未與新 transformer 重跑混合。
- 混合後 ranking 更好，但需要 PyTorch/transformers、模型目錄約數百 MB，且 Toolforge 只有 CPU；部署與每月重訓成本明顯增加。
- 舊 CPU 實驗（1 epoch `hfl/chinese-roberta-wwm-ext`：test AP 0.612、`ready=false`）已不代表目前結果。

## 建議

1. 若要把 transformer 納入 production，先解決 CPU 推論成本或提供穩定的 GPU 推論服務。
2. 用同一份 production split 做 threshold 選擇，並重新檢查 `precision ≥ 0.99 / recall ≥ 0.10` 的門檻。
3. 不要在未重新校準前切換 `kind="transformer"`。
