"""Re-fit the GBDT Platt calibration on validation and re-evaluate on test."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from tools.train_gbdt import feature_matrix
from vandalbot.metrics import choose_threshold, confusion, format_summary, summary
from vandalbot.model import PlattCalibrator
from vandalbot.types import parse_timestamp


def main() -> int:
    rows = [json.loads(line) for line in Path("data/sections.jsonl").read_text(encoding="utf-8").split("\n") if line]
    for row in rows:
        row["_ts"] = parse_timestamp(row["timestamp"])
    hold = {int(r["revid"]) for r in rows if r.get("source") == "vip" and int(r["revid"]) % 5 == 0}
    base = [r for r in rows if int(r["revid"]) not in hold]
    cut = parse_timestamp("2026-11-05T00:00:00Z")
    test = [r for r in base if r["_ts"] >= cut]
    pool = sorted([r for r in base if r["_ts"] < cut], key=lambda r: r["_ts"])
    n_val = max(5, int(len(pool) * 0.15))
    val = pool[-n_val:]

    meta = json.loads(Path("artifacts_gbdt/feature_meta.json").read_text(encoding="utf-8"))
    names = meta["feature_names"]
    model = joblib.load("artifacts_gbdt/model.joblib")

    def logits(rows_):
        p = np.clip(model.predict_proba(feature_matrix(rows_, names))[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    y_val = np.array([r["label"] for r in val], float)
    y_test = np.array([r["label"] for r in test], float)
    cal = PlattCalibrator.fit(logits(val), y_val)
    p_val, p_test = cal.predict(logits(val)), cal.predict(logits(test))
    chosen = choose_threshold(y_val, p_val, 0.99, 0.10)
    auto = max(float(chosen["threshold"]) if chosen.get("ready") else 0.995, 0.85)
    cm = confusion(y_test, p_test, auto)
    th_path = Path("artifacts_gbdt/thresholds.json")
    th = json.loads(th_path.read_text(encoding="utf-8"))
    th["calibration"] = cal.to_dict()
    th["auto"] = auto
    th["ready"] = bool(chosen.get("ready") and cm["precision"] >= 0.99)
    th_path.write_text(json.dumps(th, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_path = Path("artifacts_gbdt/metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["calibration"] = cal.to_dict()
    metrics["auto"] = auto
    metrics["test"] = summary(y_test, p_test, auto)
    metrics["val"] = summary(y_val, p_val, auto)
    metrics["ready"] = th["ready"]
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"calibration {cal.to_dict()} auto={auto:.4f}")
    print(format_summary("val", metrics["val"]))
    print(format_summary("test", metrics["test"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
