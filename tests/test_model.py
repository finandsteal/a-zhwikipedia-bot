from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from vandalbot.features import NUMERIC_FEATURES, FeatureBundle
from vandalbot.model import DANModel, ModelMeta, SPECIAL_TOKENS


def _tiny_model() -> tuple[DANModel, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    vocab = SPECIAL_TOKENS + [f"t{i}" for i in range(8)]
    meta = ModelMeta(
        feature_names=list(NUMERIC_FEATURES),
        mean=[0.0] * len(NUMERIC_FEATURES),
        std=[1.0] * len(NUMERIC_FEATURES),
        embed_dim=3,
        hidden_num=2,
        hidden1=4,
        hidden2=3,
        vocab_size=len(vocab),
    )
    model = DANModel.create(meta, vocab, seed=7)
    batch = {
        "xa": np.array([[2, 3, 0], [4, 5, 6]], dtype=np.int32),
        "ma": np.array([[1, 1, 0], [1, 1, 1]], dtype=bool),
        "xr": np.array([[2, 0], [7, 8]], dtype=np.int32),
        "mr": np.array([[1, 0], [1, 1]], dtype=bool),
        "xm": np.array([[3], [9]], dtype=np.int32),
        "mm": np.array([[1], [1]], dtype=bool),
        "xn": np.random.default_rng(3).normal(size=(2, len(NUMERIC_FEATURES))),
    }
    y = np.array([1.0, 0.0])
    w = np.array([1.0, 1.0])
    return model, batch, y, w


class ModelTests(unittest.TestCase):
    def test_gradient_check(self) -> None:
        model, batch, y, w = _tiny_model()
        loss, grads = model.loss_and_grads(
            batch, y, w, dropout=0.0, rng=np.random.default_rng(0), l2=0.0
        )
        self.assertTrue(np.isfinite(loss))

        def numeric(name: str, index: tuple[int, ...], eps: float = 1e-6) -> float:
            param = model.params[name]
            original = float(param[index])
            param[index] = original + eps
            plus, _ = model.loss_and_grads(
                batch, y, w, dropout=0.0, rng=np.random.default_rng(0), l2=0.0
            )
            param[index] = original - eps
            minus, _ = model.loss_and_grads(
                batch, y, w, dropout=0.0, rng=np.random.default_rng(0), l2=0.0
            )
            param[index] = original
            return (plus - minus) / (2 * eps)

        for name, index in (("W3", (0, 0)), ("b1", (1,)), ("Wn", (0, 1))):
            expected = numeric(name, index)
            actual = float(grads[name][index])
            self.assertAlmostEqual(actual, expected, places=5, msg=name)

    def test_save_load_and_predict(self) -> None:
        model, _batch, _y, _w = _tiny_model()
        bundle = FeatureBundle(
            added_tokens=["t2", "t3"],
            removed_tokens=["t4"],
            meta_tokens=["t5"],
            numeric=np.zeros(len(NUMERIC_FEATURES), dtype=np.float32),
        )
        logits = model.predict_logits([bundle])
        self.assertEqual(logits.shape, (1,))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            model.save(base / "m.npz", base / "v.json", base / "meta.json")
            loaded = DANModel.load(base / "m.npz", base / "v.json", base / "meta.json")
            again = loaded.predict_logits([bundle])
        self.assertAlmostEqual(float(logits[0]), float(again[0]), places=6)

    def test_meta_mismatch_rejected(self) -> None:
        model, _batch, _y, _w = _tiny_model()
        bad = ModelMeta(
            feature_names=list(NUMERIC_FEATURES)[:-1],
            mean=[0.0] * (len(NUMERIC_FEATURES) - 1),
            std=[1.0] * (len(NUMERIC_FEATURES) - 1),
            vocab_size=len(model.vocab),
        )
        with self.assertRaises(Exception):
            DANModel(bad, model.vocab, model.params)

    def test_context_bag_gradient_check(self) -> None:
        vocab = SPECIAL_TOKENS + [f"t{i}" for i in range(8)]
        meta = ModelMeta(
            feature_names=list(NUMERIC_FEATURES),
            mean=[0.0] * len(NUMERIC_FEATURES),
            std=[1.0] * len(NUMERIC_FEATURES),
            embed_dim=3,
            hidden_num=2,
            hidden1=4,
            hidden2=3,
            vocab_size=len(vocab),
            use_context_bag=True,
            max_len_context=4,
        )
        model = DANModel.create(meta, vocab, seed=7)
        batch = {
            "xa": np.array([[2, 3, 0], [4, 5, 6]], dtype=np.int32),
            "ma": np.array([[1, 1, 0], [1, 1, 1]], dtype=bool),
            "xr": np.array([[2, 0], [7, 8]], dtype=np.int32),
            "mr": np.array([[1, 0], [1, 1]], dtype=bool),
            "xm": np.array([[3], [9]], dtype=np.int32),
            "mm": np.array([[1], [1]], dtype=bool),
            "xc": np.array([[4, 7], [5, 0]], dtype=np.int32),
            "mc": np.array([[1, 1], [1, 0]], dtype=bool),
            "xn": np.random.default_rng(3).normal(size=(2, len(NUMERIC_FEATURES))),
        }
        y = np.array([1.0, 0.0])
        w = np.array([1.0, 1.0])
        loss, grads = model.loss_and_grads(
            batch, y, w, dropout=0.0, rng=np.random.default_rng(0), l2=0.0
        )
        self.assertTrue(np.isfinite(loss))

        def numeric(name: str, index: tuple[int, ...], eps: float = 1e-6) -> float:
            param = model.params[name]
            original = float(param[index])
            param[index] = original + eps
            plus, _ = model.loss_and_grads(
                batch, y, w, dropout=0.0, rng=np.random.default_rng(0), l2=0.0
            )
            param[index] = original - eps
            minus, _ = model.loss_and_grads(
                batch, y, w, dropout=0.0, rng=np.random.default_rng(0), l2=0.0
            )
            param[index] = original
            return (plus - minus) / (2 * eps)

        for name, index in (("W1", (0, 0)), ("E", (4, 0)), ("Wn", (0, 1))):
            expected = numeric(name, index)
            actual = float(grads[name][index])
            self.assertAlmostEqual(actual, expected, places=5, msg=name)


if __name__ == "__main__":
    unittest.main()
