from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.test_model import _tiny_model
from tools.build_ensemble import _fixed_threshold_chosen
from vandalbot.config import (
    AuthConfig,
    Config,
    LtaConfig,
    ModelConfig,
    PolicyConfig,
    ReportConfig,
    WikiConfig,
)
from vandalbot.ensemble import EnsembleModel
from vandalbot.features import NUMERIC_FEATURES, FeatureBundle
from vandalbot.model import DANModel, PlattCalibrator
from vandalbot.pipeline import load_runtime, model_exists, score_bundles


def _bundle() -> FeatureBundle:
    return FeatureBundle(
        added_tokens=["t2", "t3"],
        removed_tokens=["t4"],
        meta_tokens=["t5"],
        numeric=np.zeros(len(NUMERIC_FEATURES), dtype=np.float32),
    )


class EnsembleTests(unittest.TestCase):
    def test_fixed_threshold_readiness(self) -> None:
        y = np.asarray([1, 1, 0, 0], dtype=np.float64)
        p = np.asarray([0.99, 0.20, 0.10, 0.05], dtype=np.float64)
        chosen = _fixed_threshold_chosen(y, p, 0.90, 0.99, 0.40)
        self.assertAlmostEqual(chosen["threshold"], 0.90)
        self.assertAlmostEqual(chosen["precision"], 1.0)
        self.assertAlmostEqual(chosen["recall"], 0.5)
        self.assertTrue(chosen["ready"])
        self.assertFalse(_fixed_threshold_chosen(y, p, 0.90, 0.99, 0.60)["ready"])

    def test_averages_member_probabilities(self) -> None:
        model_a, _batch, _y, _w = _tiny_model()
        model_b = DANModel.create(model_a.meta, model_a.vocab, seed=8)
        cal_a = PlattCalibrator(a=0.7, b=-0.2, fitted=True)
        cal_b = PlattCalibrator(a=1.1, b=0.1, fitted=True)
        bundles = [_bundle()]
        ensemble = EnsembleModel([(model_a, cal_a), (model_b, cal_b)])

        expected = (
            cal_a.predict(model_a.predict_logits(bundles))
            + cal_b.predict(model_b.predict_logits(bundles))
        ) / 2.0
        np.testing.assert_allclose(ensemble.predict_proba(bundles), expected)
        recovered = 1.0 / (1.0 + np.exp(-ensemble.predict_logits(bundles)))
        np.testing.assert_allclose(recovered, expected)

    def test_load_runtime_reads_manifest(self) -> None:
        model_a, _batch, _y, _w = _tiny_model()
        model_b = DANModel.create(model_a.meta, model_a.vocab, seed=8)
        cal_a = PlattCalibrator(a=0.8, b=-0.1, fitted=True)
        cal_b = PlattCalibrator(a=1.0, b=0.0, fitted=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, model, cal in (
                ("m1", model_a, cal_a),
                ("m2", model_b, cal_b),
            ):
                base = root / name
                model.save(
                    base / "model.npz",
                    base / "vocab.json",
                    base / "feature_meta.json",
                )
                (base / "thresholds.json").write_text(
                    json.dumps(
                        {
                            "auto": 0.9,
                            "review": 0.5,
                            "ready": True,
                            "calibration": cal.to_dict(),
                        }
                    ),
                    encoding="utf-8",
                )
            ensemble_dir = root / "ens"
            ensemble_dir.mkdir()
            (ensemble_dir / "manifest.json").write_text(
                json.dumps({"members": ["m1", "m2"]}), encoding="utf-8"
            )
            (ensemble_dir / "thresholds.json").write_text(
                json.dumps(
                    {
                        "auto": 0.84,
                        "review": 0.52,
                        "ready": True,
                        "calibration": {"a": 1.0, "b": 0.0, "fitted": False},
                    }
                ),
                encoding="utf-8",
            )
            cfg = Config(
                wiki=WikiConfig(),
                auth=AuthConfig(),
                model=ModelConfig(kind="ensemble", ensemble_dir="ens"),
                policy=PolicyConfig(),
                lta=LtaConfig(),
                report=ReportConfig(),
                source_path=root / "config.toml",
            )
            self.assertTrue(model_exists(cfg))
            model, thresholds, _lta = load_runtime(cfg)
            self.assertIsInstance(model, EnsembleModel)
            self.assertAlmostEqual(thresholds.auto, 0.84)
            _logits, scores = score_bundles(model, thresholds.calibration, [_bundle()])
            expected = (
                cal_a.predict(model_a.predict_logits([_bundle()]))
                + cal_b.predict(model_b.predict_logits([_bundle()]))
            ) / 2.0
            np.testing.assert_allclose(scores, expected)


if __name__ == "__main__":
    unittest.main()
