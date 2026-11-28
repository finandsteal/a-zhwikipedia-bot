"""ClueBot NG-style components: word/phrase Naive Bayes + neural stacking.

ClueBot NG's published design feeds Bayesian word/phrase scores into a neural
network and picks the threshold from a target false-positive rate.  This module
implements the same *idea* for Chinese text with character/bigram tokens; it is
not a copy of ClueBot NG's source code.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import tokenize
from .metrics import confusion


@dataclass
class NaiveBayesModel:
    alpha: float = 1.0
    min_count: int = 3
    max_vocab: int = 60_000
    pos: dict[str, int] = field(default_factory=dict)
    neg: dict[str, int] = field(default_factory=dict)
    vocab: set[str] = field(default_factory=set)
    n_pos: int = 0
    n_neg: int = 0

    def tokens_for(self, added: str, removed: str) -> list[str]:
        return ["+" + t for t in tokenize(added, 240)] + [
            "-" + t for t in tokenize(removed, 240)
        ]

    def fit(self, rows: list[dict]) -> "NaiveBayesModel":
        counts: dict[tuple[str, int], int] = {}
        for row in rows:
            y = int(row["label"])
            toks = set(self.tokens_for(str(row.get("added", "")), str(row.get("removed", ""))))
            for tok in toks:
                counts[(tok, y)] = counts.get((tok, y), 0) + 1
        # Keep tokens with enough total document frequency.
        totals: dict[str, int] = {}
        for (tok, _y), n in counts.items():
            totals[tok] = totals.get(tok, 0) + n
        keep = {
            tok for tok, n in totals.items()
            if n >= self.min_count
        }
        if len(keep) > self.max_vocab:
            keep = set(sorted(keep, key=lambda t: totals[t], reverse=True)[: self.max_vocab])
        self.vocab = keep
        self.pos = {t: counts.get((t, 1), 0) for t in keep}
        self.neg = {t: counts.get((t, 0), 0) for t in keep}
        self.n_pos = sum(1 for r in rows if int(r["label"]) == 1)
        self.n_neg = sum(1 for r in rows if int(r["label"]) == 0)
        return self

    def score(self, added: str, removed: str) -> float:
        toks = self.tokens_for(added, removed)
        if not toks:
            return 0.0
        v = max(1, len(self.vocab))
        pos_den = self.n_pos + self.alpha * v
        neg_den = self.n_neg + self.alpha * v
        total = 0.0
        used = 0
        for tok in toks:
            if tok not in self.vocab:
                continue
            lp = math.log((self.pos.get(tok, 0) + self.alpha) / pos_den)
            ln = math.log((self.neg.get(tok, 0) + self.alpha) / neg_den)
            total += lp - ln
            used += 1
        if used == 0:
            return 0.0
        # Length-normalised log-odds, roughly in [-3, 3].
        return total / math.sqrt(used)

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "min_count": self.min_count,
            "max_vocab": self.max_vocab,
            "pos": self.pos,
            "neg": self.neg,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "NaiveBayesModel":
        model = cls(
            alpha=float(raw.get("alpha", 1.0)),
            min_count=int(raw.get("min_count", 3)),
            max_vocab=int(raw.get("max_vocab", 60_000)),
            pos={str(k): int(v) for k, v in raw.get("pos", {}).items()},
            neg={str(k): int(v) for k, v in raw.get("neg", {}).items()},
            n_pos=int(raw.get("n_pos", 0)),
            n_neg=int(raw.get("n_neg", 0)),
        )
        model.vocab = set(model.pos) | set(model.neg)
        return model

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NaiveBayesModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class LogisticStack:
    weights: np.ndarray
    bias: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = x @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict:
        return {"weights": self.weights.tolist(), "bias": self.bias}

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, iterations: int = 200, lr: float = 0.1) -> "LogisticStack":
        n, d = x.shape
        w = np.zeros(d)
        b = 0.0
        for _ in range(iterations):
            p = 1.0 / (1.0 + np.exp(-(x @ w + b)))
            g = x.T @ (p - y) / n
            gb = float((p - y).mean())
            w -= lr * g
            b -= lr * gb
        return cls(weights=w, bias=float(b))


def threshold_at_fpr(y: np.ndarray, score: np.ndarray, max_fpr: float) -> dict:
    """Lowest threshold whose empirical FPR is <= max_fpr (max recall)."""
    y = np.asarray(y, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    negatives = max(1.0, float((y <= 0).sum()))
    best = None
    for threshold in np.unique(score):
        cm = confusion(y, score, float(threshold))
        if cm["false_positive_rate"] <= max_fpr:
            if best is None or cm["recall"] > best["recall"]:
                best = cm
    if best is None:
        best = confusion(y, score, 1.0)
    return best
