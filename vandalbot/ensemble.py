"""Probability-averaged ensemble of DAN models.

Each member keeps its own vocabulary, feature metadata, and Platt calibrator,
so seeds trained with identical data but different random initialisations can
be combined without retraining.  The ensemble exposes the same
``predict_logits`` interface as :class:`vandalbot.model.DANModel`, but the
returned value is the log-odds of the averaged calibrated probability.  With
an identity ensemble calibrator, ``score_bundles`` therefore reports the true
average probability.
"""

from __future__ import annotations

import numpy as np

from .errors import ModelError
from .model import DANModel, PlattCalibrator, _sigmoid


class EnsembleModel:
    def __init__(
        self,
        members: list[tuple[DANModel, PlattCalibrator]],
        weights: list[float] | None = None,
    ):
        if not members:
            raise ModelError("ensemble must contain at least one model")
        if weights is not None and len(weights) != len(members):
            raise ModelError("ensemble weights must match the member count")
        if weights is not None and any(float(w) <= 0 for w in weights):
            raise ModelError("ensemble weights must be positive")
        self.members = list(members)
        self.weights = (
            [float(w) for w in weights]
            if weights is not None
            else [1.0] * len(self.members)
        )

    def predict_proba(
        self,
        bundles,
        batch_size: int = 256,
    ) -> np.ndarray:
        total = 0.0
        averaged: np.ndarray | None = None
        for (model, calibrator), weight in zip(self.members, self.weights):
            logits = model.predict_logits(bundles, batch_size=batch_size)
            probs = (
                calibrator.predict(logits)
                if calibrator.fitted
                else _sigmoid(logits)
            )
            weighted = probs * weight
            averaged = weighted if averaged is None else averaged + weighted
            total += weight
        if averaged is None or total <= 0:
            raise ModelError("ensemble produced no predictions")
        return np.clip(averaged / total, 1e-9, 1.0 - 1e-9)

    def predict_logits(
        self,
        bundles,
        batch_size: int = 256,
    ) -> np.ndarray:
        probs = self.predict_proba(bundles, batch_size=batch_size)
        return np.log(probs / (1.0 - probs))

    def predict(
        self,
        bundles,
        batch_size: int = 256,
    ) -> np.ndarray:
        return self.predict_proba(bundles, batch_size=batch_size)
