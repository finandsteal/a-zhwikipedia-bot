"""A small, dependency-light neural network for vandalism scoring.

Architecture
------------
Three mean-pooled embedding bags (added text, removed text, metadata such as
the edit summary and title) are concatenated with a dense projection of the
numeric features, then passed through two ReLU layers and a sigmoid output.
Models trained on dataset rows with ``paragraph_context`` add a fourth
mean-pooled context bag for the changed paragraph.
This is a "deep averaging network" variant: cheap on CPU, robust to the mixed
traditional/simplified Chinese and wiki markup found on zh.wikipedia, and easy
to audit.  Gradients are implemented by hand so the project needs only numpy.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .errors import ModelError
from .features import NUMERIC_FEATURES, FeatureBundle

PAD_ID = 0
UNK_ID = 1
SPECIAL_TOKENS = ["<pad>", "<unk>"]


@dataclass(frozen=True)
class ModelMeta:
    feature_names: list[str]
    mean: list[float]
    std: list[float]
    max_len_added: int = 220
    max_len_removed: int = 220
    max_len_meta: int = 96
    max_len_context: int = 1024
    use_context_bag: bool = False
    embed_dim: int = 64
    hidden_num: int = 32
    hidden1: int = 128
    hidden2: int = 64
    vocab_size: int = 2
    trained_at: str = ""
    version: int = 1

    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "mean": self.mean,
            "std": self.std,
            "max_len_added": self.max_len_added,
            "max_len_removed": self.max_len_removed,
            "max_len_meta": self.max_len_meta,
            "max_len_context": self.max_len_context,
            "use_context_bag": self.use_context_bag,
            "embed_dim": self.embed_dim,
            "hidden_num": self.hidden_num,
            "hidden1": self.hidden1,
            "hidden2": self.hidden2,
            "vocab_size": self.vocab_size,
            "trained_at": self.trained_at,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelMeta":
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Numerically stable for large |x|.
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _scatter_add(dest: np.ndarray, ids: np.ndarray, values: np.ndarray) -> None:
    """dest[ids[i]] += values[i], without the slowness of np.add.at."""
    flat_ids = ids.reshape(-1).astype(np.int64, copy=False)
    flat_values = values.reshape(-1, dest.shape[1])
    for col in range(dest.shape[1]):
        dest[:, col] += np.bincount(
            flat_ids, weights=flat_values[:, col], minlength=dest.shape[0]
        )


class DANModel:
    def __init__(self, meta: ModelMeta, vocab: list[str], params: dict[str, np.ndarray]):
        self.meta = meta
        self.vocab = vocab
        self.stoi = {tok: i for i, tok in enumerate(vocab)}
        self.params = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
        if len(vocab) != meta.vocab_size:
            raise ModelError(
                f"vocabulary size {len(vocab)} != metadata size {meta.vocab_size}"
            )
        self._validate_shapes()

    # ------------------------------------------------------------------ init
    @classmethod
    def create(cls, meta: ModelMeta, vocab: list[str], seed: int = 20261114) -> "DANModel":
        rng = np.random.default_rng(seed)
        d = meta.embed_dim
        v = len(vocab)
        f = len(meta.feature_names)
        hn, h1, h2 = meta.hidden_num, meta.hidden1, meta.hidden2
        bags = 4 if meta.use_context_bag else 3
        hcat = bags * d + hn

        def he(shape: tuple[int, ...], fan_in: int) -> np.ndarray:
            return rng.normal(0.0, math.sqrt(2.0 / max(1, fan_in)), size=shape)

        params = {
            "E": rng.normal(0.0, 0.05, size=(v, d)),
            "Wn": he((f, hn), f),
            "bn": np.zeros(hn),
            "W1": he((hcat, h1), hcat),
            "b1": np.zeros(h1),
            "W2": he((h1, h2), h1),
            "b2": np.zeros(h2),
            "W3": he((h2, 1), h2),
            "b3": np.zeros(1),
        }
        meta = ModelMeta(
            **{
                **meta.to_dict(),
                "vocab_size": v,
                "trained_at": meta.trained_at
                or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        return cls(meta, vocab, params)

    def _validate_shapes(self) -> None:
        p = self.params
        d = self.meta.embed_dim
        f = len(self.meta.feature_names)
        bags = 4 if self.meta.use_context_bag else 3
        expected = {
            "E": (self.meta.vocab_size, d),
            "Wn": (f, self.meta.hidden_num),
            "bn": (self.meta.hidden_num,),
            "W1": (bags * d + self.meta.hidden_num, self.meta.hidden1),
            "b1": (self.meta.hidden1,),
            "W2": (self.meta.hidden1, self.meta.hidden2),
            "b2": (self.meta.hidden2,),
            "W3": (self.meta.hidden2, 1),
            "b3": (1,),
        }
        for key, shape in expected.items():
            if key not in p:
                raise ModelError(f"model parameter missing: {key}")
            if tuple(p[key].shape) != shape:
                raise ModelError(
                    f"model parameter {key} has shape {p[key].shape}, expected {shape}"
                )
        if self.meta.feature_names != list(NUMERIC_FEATURES):
            raise ModelError(
                "feature metadata does not match this code version; retrain the model"
            )

    # --------------------------------------------------------------- encoding
    def encode_batch(self, bundles: list[FeatureBundle]) -> dict[str, np.ndarray]:
        if not bundles:
            raise ValueError("empty batch")
        max_a = min(self.meta.max_len_added, max((len(b.added_tokens) for b in bundles), default=0))
        max_r = min(self.meta.max_len_removed, max((len(b.removed_tokens) for b in bundles), default=0))
        max_m = min(self.meta.max_len_meta, max((len(b.meta_tokens) for b in bundles), default=0))
        max_a = max(1, max_a)
        max_r = max(1, max_r)
        max_m = max(1, max_m)
        use_context = self.meta.use_context_bag
        max_c = (
            min(
                self.meta.max_len_context,
                max((len(b.context_tokens) for b in bundles), default=0),
            )
            if use_context
            else 0
        )
        max_c = max(1, max_c)

        n = len(bundles)
        xa = np.zeros((n, max_a), dtype=np.int32)
        ma = np.zeros((n, max_a), dtype=bool)
        xr = np.zeros((n, max_r), dtype=np.int32)
        mr = np.zeros((n, max_r), dtype=bool)
        xm = np.zeros((n, max_m), dtype=np.int32)
        mm = np.zeros((n, max_m), dtype=bool)
        xc = np.zeros((n, max_c), dtype=np.int32) if use_context else None
        mc = np.zeros((n, max_c), dtype=bool) if use_context else None
        xn = np.zeros((n, len(self.meta.feature_names)), dtype=np.float64)
        mean = np.asarray(self.meta.mean, dtype=np.float64)
        std = np.asarray(self.meta.std, dtype=np.float64)
        std = np.where(std <= 1e-8, 1.0, std)

        for i, bundle in enumerate(bundles):
            bags = [
                (xa, ma, bundle.added_tokens, max_a),
                (xr, mr, bundle.removed_tokens, max_r),
                (xm, mm, bundle.meta_tokens, max_m),
            ]
            if use_context:
                bags.append((xc, mc, bundle.context_tokens, max_c))
            for ids, mask, tokens, limit in bags:
                take = tokens[:limit]
                if take:
                    ids[i, : len(take)] = [self.stoi.get(t, UNK_ID) for t in take]
                    mask[i, : len(take)] = True
            xn[i] = (bundle.numeric - mean) / std
        np.clip(xn, -8.0, 8.0, out=xn)
        batch = {
            "xa": xa, "ma": ma, "xr": xr, "mr": mr,
            "xm": xm, "mm": mm, "xn": xn,
        }
        if use_context:
            batch["xc"] = xc
            batch["mc"] = mc
        return batch

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        batch: dict[str, np.ndarray],
        *,
        training: bool = False,
        dropout: float = 0.3,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict]:
        p = self.params
        E = p["E"]
        d = self.meta.embed_dim

        def bag(ids: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            emb = E[ids]
            emb = emb * mask[..., None]
            count = np.maximum(mask.sum(axis=1, keepdims=True), 1).astype(np.float64)
            return emb.sum(axis=1) / count, count

        ha, ca = bag(batch["xa"], batch["ma"])
        hr, cr = bag(batch["xr"], batch["mr"])
        hm, cm = bag(batch["xm"], batch["mm"])
        hc = cc = None
        if self.meta.use_context_bag:
            hc, cc = bag(batch["xc"], batch["mc"])
        hn_pre = batch["xn"] @ p["Wn"] + p["bn"]
        hn = np.maximum(hn_pre, 0.0)
        if self.meta.use_context_bag:
            h = np.concatenate([ha, hr, hm, hc, hn], axis=1)
        else:
            h = np.concatenate([ha, hr, hm, hn], axis=1)

        z1 = np.maximum(h @ p["W1"] + p["b1"], 0.0)
        drop1 = np.ones_like(z1)
        if training and dropout > 0:
            assert rng is not None
            keep = 1.0 - dropout
            drop1 = (rng.random(z1.shape) < keep).astype(np.float64) / keep
        z1d = z1 * drop1

        z2 = np.maximum(z1d @ p["W2"] + p["b2"], 0.0)
        drop2 = np.ones_like(z2)
        if training and dropout > 0:
            assert rng is not None
            keep = 1.0 - dropout
            drop2 = (rng.random(z2.shape) < keep).astype(np.float64) / keep
        z2d = z2 * drop2

        logit = (z2d @ p["W3"])[:, 0] + p["b3"][0]
        cache = {
            "ha": ha, "ca": ca, "hr": hr, "cr": cr, "hm": hm, "cm": cm,
            "hc": hc, "cc": cc,
            "hn_pre": hn_pre, "hn": hn, "h": h,
            "z1": z1, "z1d": z1d, "drop1": drop1,
            "z2": z2, "z2d": z2d, "drop2": drop2,
            "batch": batch,
        }
        return logit, cache

    # --------------------------------------------------------------- backward
    def loss_and_grads(
        self,
        batch: dict[str, np.ndarray],
        y: np.ndarray,
        weights: np.ndarray,
        *,
        dropout: float = 0.3,
        rng: np.random.Generator | None = None,
        l2: float = 0.0,
    ) -> tuple[float, dict[str, np.ndarray]]:
        y = y.astype(np.float64)
        w = weights.astype(np.float64)
        w_sum = max(1e-12, w.sum())
        logit, cache = self.forward(batch, training=True, dropout=dropout, rng=rng)
        bce = np.logaddexp(0.0, logit) - y * logit
        loss = float((w * bce).sum() / w_sum)
        p = self.params

        dlogit = (w * (_sigmoid(logit) - y)) / w_sum
        grads: dict[str, np.ndarray] = {}
        grads["W3"] = cache["z2d"].T @ dlogit[:, None]
        grads["b3"] = np.asarray([dlogit.sum()])

        dz2d = dlogit[:, None] * p["W3"][:, 0][None, :]
        dz2_pre = dz2d * cache["drop2"] * (cache["z2"] > 0)
        grads["W2"] = cache["z1d"].T @ dz2_pre
        grads["b2"] = dz2_pre.sum(axis=0)

        dz1d = dz2_pre @ p["W2"].T
        dz1_pre = dz1d * cache["drop1"] * (cache["z1"] > 0)
        grads["W1"] = cache["h"].T @ dz1_pre
        grads["b1"] = dz1_pre.sum(axis=0)

        dh = dz1_pre @ p["W1"].T
        d = self.meta.embed_dim
        if self.meta.use_context_bag:
            dha, dhr, dhm, dhc, dhn = (
                dh[:, :d],
                dh[:, d:2 * d],
                dh[:, 2 * d:3 * d],
                dh[:, 3 * d:4 * d],
                dh[:, 4 * d:],
            )
        else:
            dha, dhr, dhm, dhn = (
                dh[:, :d], dh[:, d:2 * d], dh[:, 2 * d:3 * d], dh[:, 3 * d:],
            )
        dhn_pre = dhn * (cache["hn"] > 0)
        grads["Wn"] = batch["xn"].T @ dhn_pre
        grads["bn"] = dhn_pre.sum(axis=0)

        def demb(d_bag: np.ndarray, count: np.ndarray) -> np.ndarray:
            return (d_bag / count)[:, None, :]

        id_arrays = [batch["xa"].reshape(-1), batch["xr"].reshape(-1), batch["xm"].reshape(-1)]
        val_arrays = [
            (demb(dha, cache["ca"]) * batch["ma"][..., None]).reshape(-1, d),
            (demb(dhr, cache["cr"]) * batch["mr"][..., None]).reshape(-1, d),
            (demb(dhm, cache["cm"]) * batch["mm"][..., None]).reshape(-1, d),
        ]
        if self.meta.use_context_bag:
            id_arrays.append(batch["xc"].reshape(-1))
            val_arrays.append(
                (demb(dhc, cache["cc"]) * batch["mc"][..., None]).reshape(-1, d)
            )
        all_ids = np.concatenate(id_arrays)
        all_vals = np.concatenate(val_arrays, axis=0)
        grads["E"] = np.zeros_like(p["E"])
        _scatter_add(grads["E"], all_ids, all_vals)

        if l2 > 0:
            for name in ("E", "Wn", "W1", "W2", "W3"):
                grads[name] = grads[name] + l2 * p[name]
        return loss, grads

    # -------------------------------------------------------------- inference
    def predict_logits(
        self,
        bundles: list[FeatureBundle],
        *,
        batch_size: int = 256,
    ) -> np.ndarray:
        out: list[np.ndarray] = []
        for start in range(0, len(bundles), batch_size):
            chunk = bundles[start:start + batch_size]
            batch = self.encode_batch(chunk)
            logits, _ = self.forward(batch, training=False)
            out.append(logits)
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float64)

    def predict_proba(self, bundles: list[FeatureBundle]) -> np.ndarray:
        return _sigmoid(self.predict_logits(bundles))

    # ------------------------------------------------------------- persistence
    def save(self, model_path: str | Path, vocab_path: str | Path,
             meta_path: str | Path) -> None:
        model_path = Path(model_path)
        vocab_path = Path(vocab_path)
        meta_path = Path(meta_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        vocab_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(model_path, **self.params)
        vocab_path.write_text(
            json.dumps(self.vocab, ensure_ascii=False), encoding="utf-8"
        )
        meta_path.write_text(
            json.dumps(self.meta.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, model_path: str | Path, vocab_path: str | Path,
             meta_path: str | Path) -> "DANModel":
        model_path, vocab_path, meta_path = map(Path, (model_path, vocab_path, meta_path))
        for path in (model_path, vocab_path, meta_path):
            if not path.is_file():
                raise ModelError(f"model file not found: {path}")
        try:
            meta = ModelMeta.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
            vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
            with np.load(model_path) as data:
                params = {k: data[k] for k in data.files}
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            raise ModelError(f"could not load model: {exc}") from exc
        if not isinstance(vocab, list) or not all(isinstance(t, str) for t in vocab):
            raise ModelError("vocab.json must be a JSON list of strings")
        return cls(meta, vocab, params)


@dataclass
class PlattCalibrator:
    a: float = 1.0
    b: float = 0.0
    fitted: bool = False

    def predict(self, logits: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a * np.asarray(logits, dtype=np.float64) + self.b)

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "fitted": self.fitted}

    @classmethod
    def from_dict(cls, raw: dict) -> "PlattCalibrator":
        return cls(a=float(raw.get("a", 1.0)), b=float(raw.get("b", 0.0)),
                   fitted=bool(raw.get("fitted", False)))

    @classmethod
    def fit(
        cls,
        logits: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray | None = None,
        iterations: int = 100,
    ) -> "PlattCalibrator":
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64)
        if z.size == 0 or len(np.unique(y)) < 2:
            return cls()
        a, b = 1.0, 0.0
        ridge = 1e-6

        def loss(a_: float, b_: float) -> float:
            eta = a_ * z + b_
            return float((w * (np.logaddexp(0.0, eta) - y * eta)).sum())

        current = loss(a, b)
        for _ in range(iterations):
            p = _sigmoid(a * z + b)
            r = w * (p - y)
            g = np.array([(r * z).sum(), r.sum()])
            s = w * p * (1.0 - p)
            h = np.array(
                [
                    [(s * z * z).sum() + ridge, (s * z).sum()],
                    [(s * z).sum(), s.sum() + ridge],
                ]
            )
            try:
                step = np.linalg.solve(h, g)
            except np.linalg.LinAlgError:
                break
            # Damped Newton keeps the calibration monotone and stable.
            scale = 1.0
            improved = False
            for _ in range(12):
                cand_a, cand_b = a - scale * step[0], b - scale * step[1]
                cand_loss = loss(cand_a, cand_b)
                if cand_loss < current - 1e-12:
                    a, b, current = cand_a, cand_b, cand_loss
                    improved = True
                    break
                scale *= 0.5
            if not improved:
                break
        if not np.isfinite(a) or not np.isfinite(b) or a <= 0:
            return cls()
        return cls(a=float(np.clip(a, 0.05, 20.0)), b=float(np.clip(b, -30.0, 30.0)),
                   fitted=True)


class Adam:
    """A small Adam optimizer with global-norm gradient clipping."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        *,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_norm: float = 5.0,
    ):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.clip_norm = clip_norm
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        norm = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        scale = min(1.0, self.clip_norm / (norm + 1e-12))
        for key, grad in grads.items():
            g = grad * scale
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[key] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1.0 - self.beta2 ** self.t)
            self.params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
