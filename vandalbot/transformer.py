"""Runtime wrapper for the Chinese RoBERTa diff classifier."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .thresholds import Thresholds
from .types import Edit


class TransformerModel:
    def __init__(self, model_dir, thresholds: Thresholds):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.thresholds = thresholds

    @classmethod
    def load(cls, directory) -> "TransformerModel":
        from pathlib import Path
        d = Path(directory)
        return cls(d / "model", Thresholds.load(d / "thresholds.json"))

    def predict(self, edit: Edit, old_text: str, new_text: str) -> tuple[float, float]:
        text = (
            f"{edit.title} [SEP] {edit.comment} [SEP] "
            f"刪除：{(old_text or '')[:1200]} [SEP] 新增：{(new_text or '')[:1200]}"
        )
        enc = self.tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**enc).logits[0]
        diff = float((logits[1] - logits[0]).item())
        score = float(self.thresholds.calibration.predict(np.asarray([diff]))[0])
        return diff, score
