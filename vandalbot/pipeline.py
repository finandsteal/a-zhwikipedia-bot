"""Glue between revisions, features, and the model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .diff import DiffText, extract_diff
from .features import FeatureBundle, build_feature_bundle, context_window
from .lta import LtaMatch, LtaMatcher
from .model import DANModel, PlattCalibrator
from .thresholds import Thresholds
from .types import Edit


@dataclass
class ScoredEdit:
    edit: Edit
    diff: DiffText
    bundle: FeatureBundle
    lta: LtaMatch
    logit: float
    score: float


def build_bundle(
    edit: Edit,
    old_text: str,
    new_text: str,
    *,
    lta_matcher: LtaMatcher | None = None,
) -> tuple[FeatureBundle, DiffText, LtaMatch]:
    diff = extract_diff(old_text, new_text)
    lta = lta_matcher.match(edit) if lta_matcher else LtaMatch()
    context = "\n".join(
        part for part in context_window(old_text, new_text) if part
    )
    bundle = build_feature_bundle(
        edit,
        diff,
        lta_match=lta.score,
        lta_target=1.0 if lta.target_hit else 0.0,
        context=context,
    )
    return bundle, diff, lta


def score_bundles(
    model: DANModel,
    calibrator: PlattCalibrator,
    bundles: list[FeatureBundle],
) -> tuple[np.ndarray, np.ndarray]:
    logits = model.predict_logits(bundles)
    scores = calibrator.predict(logits) if calibrator.fitted else 1.0 / (
        1.0 + np.exp(-logits)
    )
    return logits, scores


def load_runtime(config: Config) -> tuple[DANModel, Thresholds, LtaMatcher]:
    model = DANModel.load(
        config.resolve(config.model.path),
        config.resolve(config.model.vocab_path),
        config.resolve(config.model.meta_path),
    )
    thresholds = Thresholds.load(config.resolve(config.model.thresholds_path))
    rules_path = config.resolve(config.lta.rules_path)
    lta = LtaMatcher.from_path(rules_path, enabled=config.lta.enabled)
    return model, thresholds, lta


def model_exists(config: Config) -> bool:
    paths = (
        config.resolve(config.model.path),
        config.resolve(config.model.vocab_path),
        config.resolve(config.model.meta_path),
    )
    return all(Path(p).is_file() for p in paths)
