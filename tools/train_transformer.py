"""Fine-tune a Chinese RoBERTa for diff classification (CPU-friendly)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from vandalbot.metrics import average_precision, choose_threshold, confusion, summary
from vandalbot.model import PlattCalibrator
from vandalbot.transformer import transformer_input_text
from vandalbot.types import parse_timestamp

BASE = "hfl/chinese-roberta-wwm-ext"


class DiffDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=512):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        text = transformer_input_text(
            str(r.get("title", "")),
            str(r.get("comment", "")),
            paragraph_context=str(r.get("paragraph_context", "") or ""),
            removed=str(r.get("removed", "") or ""),
            added=str(r.get("added", "") or ""),
        )
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors=None,
        )
        enc["labels"] = int(r["label"])
        return {k: torch.tensor(v) for k, v in enc.items()}


class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = F.cross_entropy(
            outputs.logits, labels,
            weight=self.class_weights.to(outputs.logits.device),
        )
        return (loss, outputs) if return_outputs else loss


def encode(rows, tokenizer, max_length):
    ds = DiffDataset(rows, tokenizer, max_length)
    return [ds[i] for i in range(len(ds))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="hfl/rbt6")
    ap.add_argument("--data", default="data/dataset.jsonl")
    ap.add_argument("--train-data", default="")
    ap.add_argument("--val-data", default="")
    ap.add_argument("--test-data", default="")
    ap.add_argument("--out", default="artifacts_transformer")
    ap.add_argument("--test-after", default="2026-11-05T00:00:00Z")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--freeze-layers", type=int, default=0)
    ap.add_argument("--target-precision", type=float, default=0.99)
    ap.add_argument("--min-recall", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    custom = (args.train_data, args.val_data, args.test_data)
    if any(custom) and not all(custom):
        raise SystemExit("--train-data, --val-data and --test-data must be given together")
    if all(custom):
        train = [json.loads(l) for l in Path(args.train_data).read_text(encoding="utf-8").split("\n") if l]
        val = [json.loads(l) for l in Path(args.val_data).read_text(encoding="utf-8").split("\n") if l]
        test = [json.loads(l) for l in Path(args.test_data).read_text(encoding="utf-8").split("\n") if l]
    else:
        rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").split("\n") if l]
        for r in rows:
            r["_ts"] = parse_timestamp(r["timestamp"])
        hold = {int(r["revid"]) for r in rows if r.get("source") == "vip" and int(r["revid"]) % 5 == 0}
        base = [r for r in rows if int(r["revid"]) not in hold]
        cut = parse_timestamp(args.test_after)
        test = [r for r in base if r["_ts"] >= cut]
        pool = sorted([r for r in base if r["_ts"] < cut], key=lambda r: r["_ts"])
        n_val = max(5, int(len(pool) * 0.15))
        train, val = pool[:-n_val], pool[-n_val:]
    if args.max_train:
        train = train[: args.max_train]
    print(f"train={len(train)} val={len(val)} test={len(test)}")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=2)
    if args.freeze_layers:
        for name, param in model.named_parameters():
            if "embeddings" in name or any(f".layer.{i}." in name for i in range(args.freeze_layers)):
                param.requires_grad = False
    train_ds = encode(train, tokenizer, args.max_length)
    val_ds = encode(val, tokenizer, args.max_length)
    test_ds = encode(test, tokenizer, args.max_length)
    y_val = np.array([r["label"] for r in val], float)
    y_test = np.array([r["label"] for r in test], float)
    pos = max(1, int(sum(r["label"] for r in train)))
    neg = max(1, len(train) - pos)
    weights = torch.tensor([1.0, neg / pos], dtype=torch.float)

    def metrics(eval_pred):
        logits, labels = eval_pred
        p = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
        return {"ap": float(average_precision(labels, p))}

    out = Path(args.out)
    args_obj = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr,
        warmup_steps=50,
        weight_decay=0.01,
        logging_steps=50,
        seed=args.seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="ap",
        greater_is_better=True,
        save_total_limit=1,
        report_to=[],
        use_cpu=args.cpu or not torch.cuda.is_available(),
        dataloader_pin_memory=not args.cpu and torch.cuda.is_available(),
        remove_unused_columns=False,
    )
    trainer = WeightedTrainer(
        class_weights=weights,
        model=model,
        args=args_obj,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=metrics,
    )
    trainer.train()
    model.save_pretrained(out / "model")
    tokenizer.save_pretrained(out / "model")

    def logits(ds):
        pred = trainer.predict(ds)
        z = torch.tensor(pred.predictions)
        return (z[:, 1] - z[:, 0]).numpy()

    val_logits, test_logits = logits(val_ds), logits(test_ds)
    cal = PlattCalibrator.fit(val_logits, y_val)
    p_val, p_test = cal.predict(val_logits), cal.predict(test_logits)
    chosen = choose_threshold(
        y_val, p_val, args.target_precision, args.min_recall
    )
    auto = max(float(chosen["threshold"]) if chosen.get("ready") else 0.995, 0.85)
    cm = confusion(y_test, p_test, auto)
    ready = bool(chosen.get("ready") and cm["precision"] >= 0.99)
    metrics_out = {
        "model": args.base,
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "val": summary(y_val, p_val, auto),
        "test": summary(y_test, p_test, auto),
        "auto": auto,
        "ready": ready,
        "chosen_on_val": chosen,
    }
    (out / "thresholds.json").write_text(json.dumps({
        "auto": auto, "ready": ready, "calibration": cal.to_dict(),
        "val_precision": chosen.get("precision", 0.0),
        "val_recall": chosen.get("recall", 0.0),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"test": metrics_out["test"], "auto": auto, "ready": ready}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
