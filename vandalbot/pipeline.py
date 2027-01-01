"""Glue between revisions, features, and the model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config, ModelConfig
from .diff import DiffText, extract_diff
from .ensemble import EnsembleModel
from .errors import ModelError
from .features import FeatureBundle, build_feature_bundle, paragraph_context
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
    context = paragraph_context(old_text, new_text)
    bundle = build_feature_bundle(
        edit,
        diff,
        lta_match=lta.score,
        lta_target=1.0 if lta.target_hit else 0.0,
        context=context,
    )
    return bundle, diff, lta


def score_bundles(
    model: DANModel | EnsembleModel,
    calibrator: PlattCalibrator,
    bundles: list[FeatureBundle],
) -> tuple[np.ndarray, np.ndarray]:
    logits = model.predict_logits(bundles)
    scores = calibrator.predict(logits) if calibrator.fitted else 1.0 / (
        1.0 + np.exp(-logits)
    )
    return logits, scores


def _load_ensemble(
    config: Config, model_config: ModelConfig
) -> tuple[EnsembleModel, Thresholds]:
    base = config.resolve(model_config.ensemble_dir)
    manifest_path = base / "manifest.json"
    thresholds_path = base / "thresholds.json"
    if not manifest_path.is_file():
        raise ModelError(f"ensemble manifest not found: {manifest_path}")
    if not thresholds_path.is_file():
        raise ModelError(f"ensemble thresholds not found: {thresholds_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelError(f"could not read ensemble manifest: {exc}") from exc
    raw_members = manifest.get("members", [])
    if not isinstance(raw_members, list) or not raw_members:
        raise ModelError("ensemble manifest must list at least one member")

    members: list[tuple[DANModel, PlattCalibrator]] = []
    weights: list[float] = []
    for entry in raw_members:
        if isinstance(entry, str):
            path_value, weight = entry, 1.0
        elif isinstance(entry, dict):
            path_value = entry.get("path")
            try:
                weight = float(entry.get("weight", 1.0))
            except (TypeError, ValueError) as exc:
                raise ModelError(f"invalid ensemble weight: {entry}") from exc
        else:
            raise ModelError("ensemble member must be a path or object")
        if not isinstance(path_value, str) or not path_value:
            raise ModelError("ensemble member path is missing")

        member_dir = config.resolve(path_value)
        model = DANModel.load(
            member_dir / "model.npz",
            member_dir / "vocab.json",
            member_dir / "feature_meta.json",
        )
        member_thresholds = Thresholds.load(member_dir / "thresholds.json")
        members.append((model, member_thresholds.calibration))
        weights.append(weight)

    thresholds = Thresholds.load(thresholds_path)
    return EnsembleModel(members, weights), thresholds


def load_model(
    config: Config, model_config: ModelConfig | None = None
) -> tuple[DANModel | EnsembleModel, Thresholds]:
    model_config = model_config or config.model
    if model_config.kind == "ensemble":
        return _load_ensemble(config, model_config)
    if model_config.kind == "dan":
        model = DANModel.load(
            config.resolve(model_config.path),
            config.resolve(model_config.vocab_path),
            config.resolve(model_config.meta_path),
        )
        thresholds = Thresholds.load(
            config.resolve(model_config.thresholds_path)
        )
        return model, thresholds
    raise ModelError(
        f"unsupported model kind for scoring: {model_config.kind}"
    )


def load_runtime(config: Config) -> tuple[DANModel | EnsembleModel, Thresholds, LtaMatcher]:
    model, thresholds = load_model(config)
    rules_path = config.resolve(config.lta.rules_path)
    lta = LtaMatcher.from_path(rules_path, enabled=config.lta.enabled)
    return model, thresholds, lta


def model_exists(config: Config) -> bool:
    if config.model.kind == "ensemble":
        base = config.resolve(config.model.ensemble_dir)
        manifest_path = base / "manifest.json"
        if not manifest_path.is_file() or not (base / "thresholds.json").is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        raw_members = manifest.get("members", [])
        if not isinstance(raw_members, list) or not raw_members:
            return False
        for entry in raw_members:
            if isinstance(entry, str):
                path_value = entry
            elif isinstance(entry, dict):
                path_value = entry.get("path")
            else:
                return False
            if not isinstance(path_value, str) or not path_value:
                return False
            member_dir = config.resolve(path_value)
            for name in ("model.npz", "vocab.json", "feature_meta.json"):
                if not (member_dir / name).is_file():
                    return False
        return True
    paths = (
        config.resolve(config.model.path),
        config.resolve(config.model.vocab_path),
        config.resolve(config.model.meta_path),
    )
    return all(Path(p).is_file() for p in paths)
