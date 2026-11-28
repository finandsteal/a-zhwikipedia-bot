"""Runtime wrapper for the section-aware HistGradientBoosting model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .diff import DiffText, extract_diff
from .features import NUMERIC_FEATURES, FeatureBundle, build_feature_bundle, tokenize
from .sections import SectionChange, maintenance_features, section_changes
from .thresholds import Thresholds
from .types import Edit


class GBDTModel:
    def __init__(self, model, feature_names: list[str], thresholds: Thresholds,
                 dan_model=None, dan_calibrator=None):
        self.model = model
        self.feature_names = feature_names
        self.thresholds = thresholds
        self.dan_model = dan_model
        self.dan_calibrator = dan_calibrator
        self._num_index = {name: i for i, name in enumerate(NUMERIC_FEATURES)}
        self._section_names = [n for n in feature_names if n not in self._num_index]

    @classmethod
    def load(cls, directory: str | Path) -> "GBDTModel":
        d = Path(directory)
        model = joblib.load(d / "model.joblib")
        meta = json.loads((d / "feature_meta.json").read_text(encoding="utf-8"))
        thresholds = Thresholds.load(d / "thresholds.json")
        dan_model = None
        dan_cal = None
        if meta.get("stack_dan"):
            from .model import DANModel
            dan_dir = Path(meta.get("dan_artifacts") or "artifacts")
            dan_model = DANModel.load(
                dan_dir / "model.npz", dan_dir / "vocab.json", dan_dir / "feature_meta.json"
            )
            dan_cal = thresholds.calibration
        return cls(model, list(meta["feature_names"]), thresholds, dan_model, dan_cal)

    def vector(
        self, edit: Edit, old_text: str, new_text: str
    ) -> tuple[np.ndarray, FeatureBundle, DiffText, list[SectionChange]]:
        diff = extract_diff(old_text, new_text, max_chars=2000)
        bundle = build_feature_bundle(edit, diff)
        changes, section = section_changes(old_text, new_text)
        section.values.update(maintenance_features(edit, old_text, new_text, section.values))
        row = np.zeros(len(self.feature_names), dtype=np.float64)
        # Training text features use the diff text; runtime uses the full diff.
        text_tokens = set(tokenize(diff.added, 900)) | set(tokenize(diff.removed, 900))
        for i, name in enumerate(self.feature_names):
            if name in self._num_index:
                row[i] = float(bundle.numeric[self._num_index[name]])
            elif name == "dan_logit" and self.dan_model is not None:
                row[i] = float(self.dan_model.predict_logits([bundle])[0])
            elif name.startswith("txt:"):
                row[i] = 1.0 if name[4:] in text_tokens else 0.0
            else:
                row[i] = float(section.values.get(name, 0.0) or 0.0)
        return row, bundle, diff, changes

    def predict(self, edit: Edit, old_text: str, new_text: str) -> tuple[float, float]:
        row, bundle, diff, changes = self.vector(edit, old_text, new_text)
        p = float(np.clip(self.model.predict_proba(row.reshape(1, -1))[0, 1], 1e-6, 1 - 1e-6))
        logit = float(np.log(p / (1 - p)))
        score = float(self.thresholds.calibration.predict(np.asarray([logit]))[0]) if self.thresholds.calibration.fitted else p
        return logit, score
