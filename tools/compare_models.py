"""Compare two models on exactly the same post-cutoff rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.train import load_rows, row_to_bundle
from vandalbot.config import load_config
from vandalbot.metrics import confusion, summary
from vandalbot.model import DANModel
from vandalbot.thresholds import Thresholds


def _load_model(config, base: str):
    model = DANModel.load(
        Path(base) / "model.npz", Path(base) / "vocab.json",
        Path(base) / "feature_meta.json",
    )
    thresholds = Thresholds.load(Path(base) / "thresholds.json")
    return model, thresholds


def _score(model, thresholds, bundles):
    logits = model.predict_logits(bundles)
    p = thresholds.calibration.predict(logits) if thresholds.calibration.fitted else (
        1.0 / (1.0 + np.exp(-logits))
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--data", default="data/dataset_tempnew.jsonl")
    parser.add_argument("--base-artifacts", default="artifacts")
    parser.add_argument("--variant-artifacts", default="artifacts_tempnew")
    parser.add_argument("--cutoff", default="2026-11-05T00:00:00Z")
    parser.add_argument("--out", default="artifacts/compare_tempnew.json")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    base_model, base_th = _load_model(config, args.base_artifacts)
    var_model, var_th = _load_model(config, args.variant_artifacts)
    rows = [r for r in load_rows(Path(args.data)) if r["timestamp"] >= args.cutoff]
    bundles = [row_to_bundle(r) for r in rows]
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.float64)
    p_base = _score(base_model, base_th, bundles)
    p_var = _score(var_model, var_th, bundles)
    base_auto = base_th.effective_auto(config)
    var_auto = var_th.effective_auto(config)

    base_ids = {
        int(r["revid"]) for r in load_rows(Path("data/dataset.jsonl"))
        if r["timestamp"] >= args.cutoff
    }
    base_mask = np.asarray([int(r["revid"]) in base_ids for r in rows], dtype=bool)
    extra_mask = np.asarray([r.get("source") == "reverted_tempnew" for r in rows], dtype=bool)

    def block(mask, threshold_base, threshold_var):
        if not mask.any() or (y[mask] > 0).sum() == 0:
            return {}
        return {
            "n": int(mask.sum()),
            "positives": int((y[mask] > 0).sum()),
            "negatives": int((y[mask] <= 0).sum()),
            "base": summary(y[mask], p_base[mask], threshold_base),
            "variant": summary(y[mask], p_var[mask], threshold_var),
        }

    result = {
        "cutoff": args.cutoff,
        "rows": len(rows),
        "base_auto": base_auto,
        "variant_auto": var_auto,
        "all": block(np.ones_like(y, dtype=bool), base_auto, var_auto),
        "baseline_test_rows": block(base_mask, base_auto, var_auto),
        "extra_tempnew_rows": block(extra_mask | (y <= 0), base_auto, var_auto),
    }
    print(f"rows={len(rows)} base_auto={base_auto:.4f} variant_auto={var_auto:.4f}")
    for name, b in result.items():
        if not isinstance(b, dict) or "base" not in b:
            continue
        for label, s in (("base", b["base"]), ("variant", b["variant"])):
            print(
                f"{name:22s} {label:7s} n={s['n']:5d} pos={s['positives']:4.0f} "
                f"P={s['precision']:.4f} R={s['recall']:.4f} "
                f"AP={s['average_precision']:.4f} FP={s['fp']:.0f}"
            )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
