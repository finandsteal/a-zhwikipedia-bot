"""Trained thresholds and calibration metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .model import PlattCalibrator


@dataclass
class Thresholds:
    auto: float = 0.99
    review: float = 0.50
    ready: bool = False
    target_precision: float = 0.99
    val_precision: float = 0.0
    val_recall: float = 0.0
    calibration: PlattCalibrator = field(default_factory=PlattCalibrator)
    trained_at: str = ""
    test_after: str = ""
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Thresholds":
        source = Path(path)
        if not source.is_file():
            return cls()
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        return cls(
            auto=float(raw.get("auto", 0.99)),
            review=float(raw.get("review", 0.50)),
            ready=bool(raw.get("ready", False)),
            target_precision=float(raw.get("target_precision", 0.99)),
            val_precision=float(raw.get("val_precision", 0.0)),
            val_recall=float(raw.get("val_recall", 0.0)),
            calibration=PlattCalibrator.from_dict(raw.get("calibration", {})),
            trained_at=str(raw.get("trained_at", "")),
            test_after=str(raw.get("test_after", "")),
            extra=raw,
        )

    def effective_auto(self, config: Config) -> float:
        if config.policy.auto_threshold is not None:
            return max(0.50, float(config.policy.auto_threshold))
        return max(0.50, float(self.auto))

    def effective_review(self, config: Config) -> float:
        return min(float(config.policy.review_threshold), self.effective_auto(config))

    @property
    def usable(self) -> bool:
        return self.ready or self.val_precision > 0
