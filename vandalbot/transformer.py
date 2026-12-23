"""Runtime wrapper for the Chinese RoBERTa diff classifier."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .features import paragraph_context as make_paragraph_context
from .thresholds import Thresholds
from .types import Edit


def transformer_input_text(
    title: str,
    comment: str,
    *,
    paragraph_context: str = "",
    removed: str = "",
    added: str = "",
) -> str:
    if paragraph_context:
        return (
            f"{title} [SEP] {comment} [SEP] "
            f"變更段落：{paragraph_context}"
        )
    return (
        f"{title} [SEP] {comment} [SEP] "
        f"刪除：{(removed or '')[:1200]} [SEP] "
        f"新增：{(added or '')[:1200]}"
    )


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
        text = transformer_input_text(
            edit.title,
            edit.comment,
            paragraph_context=make_paragraph_context(
                old_text or "", new_text or ""
            ),
        )
        enc = self.tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**enc).logits[0]
        diff = float((logits[1] - logits[0]).item())
        score = float(self.thresholds.calibration.predict(np.asarray([diff]))[0])
        return diff, score
