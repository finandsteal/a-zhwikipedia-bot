"""Compare the deployed ensemble with Wikimedia's Automoderator scorer.

Automoderator on zh.wikipedia scores revisions with Wikimedia's Revert Risk
models (the multilingual model is enabled there at threshold 0.995; the
language-agnostic model is kept as a reference at its equivalent 0.99
threshold).  This tool evaluates the same labelled, time-split rows against
the current ensemble.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests

from tools.train import load_rows, row_to_bundle, split_rows
from vandalbot.config import load_config
from vandalbot.metrics import (
    average_precision,
    choose_threshold,
    confusion,
    roc_auc,
)
from vandalbot.pipeline import load_runtime, score_bundles

DEFAULT_MODELS = (
    "revertrisk-multilingual",
    "revertrisk-language-agnostic",
)
MODEL_THRESHOLDS = {
    "revertrisk-multilingual": 0.995,
    "revertrisk-language-agnostic": 0.990,
}
MODEL_LABELS = {
    "revertrisk-multilingual": "Automoderator (multilingual, zhwiki)",
    "revertrisk-language-agnostic": "Automoderator (language-agnostic, reference)",
}


def _load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _language_from_url(api_url: str) -> str:
    host = urlparse(api_url).hostname or "zh.wikipedia.org"
    return host.split(".")[0] or "zh"


def _fetch_score(
    session: requests.Session,
    url: str,
    revid: int,
    lang: str,
) -> tuple[int, float | None, str | None]:
    for attempt in range(3):
        try:
            response = session.post(
                url,
                json={"rev_id": revid, "lang": lang},
                timeout=60,
            )
            if response.status_code == 200:
                data = response.json()
                probability = (
                    data.get("output", {})
                    .get("probabilities", {})
                    .get("true")
                )
                version = data.get("model_version")
                return (
                    revid,
                    float(probability) if probability is not None else None,
                    str(version) if version is not None else None,
                )
            if response.status_code in {429, 500, 502, 503, 504}:
                time.sleep(2 * (attempt + 1))
                continue
            return revid, None, None
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return revid, None, None


def fetch_scores(
    config,
    revids: list[int],
    models: list[str],
    cache_path: Path,
    *,
    workers: int = 4,
) -> dict:
    cache = _load_json(cache_path)
    cache.setdefault("models", {})
    session = requests.Session()
    session.headers.update(
        {
            "Content-Type": "application/json",
            "User-Agent": config.wiki.user_agent,
            "Api-User-Agent": config.wiki.user_agent,
        }
    )
    lang = _language_from_url(config.wiki.api_url)
    for model in models:
        entry = cache["models"].setdefault(model, {"version": None, "scores": {}})
        scores = entry.setdefault("scores", {})
        missing = [
            int(revid)
            for revid in revids
            if str(revid) not in scores
        ]
        if not missing:
            continue
        url = (
            "https://api.wikimedia.org/service/lw/inference/v1/models/"
            f"{model}:predict"
        )
        print(f"fetching {model}: {len(missing)} revisions", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = [
                executor.submit(_fetch_score, session, url, revid, lang)
                for revid in missing
            ]
            for index, future in enumerate(as_completed(futures), 1):
                revid, score, version = future.result()
                scores[str(revid)] = score
                if version and not entry.get("version"):
                    entry["version"] = version
                if index % 200 == 0:
                    print(f"  {model} {index}/{len(missing)}", flush=True)
        _save_json(cache_path, cache)
    return cache


def _score_map(entry: dict, rows: list[dict]) -> np.ndarray:
    scores = entry.get("scores", {})
    return np.asarray(
        [
            scores.get(str(int(row["revid"])))
            if scores.get(str(int(row["revid"]))) is not None
            else math.nan
            for row in rows
        ],
        dtype=float,
    )


def _metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    cm = confusion(labels, scores, threshold)
    return {
        "threshold": float(threshold),
        "precision": cm["precision"],
        "recall": cm["recall"],
        "tp": cm["tp"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "tn": cm["tn"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--data", default="data/dataset.jsonl")
    parser.add_argument("--cache", default="data/automoderator_scores.json")
    parser.add_argument("--out", default="artifacts/automoderator_comparison.json")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--test-after", default="2026-11-05T00:00:00Z")
    parser.add_argument("--target-precision", type=float, default=0.99)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    model, thresholds, _lta = load_runtime(config)
    rows = load_rows(Path(args.data))
    _train, val, test, _vip = split_rows(rows, args.test_after, 0.15)
    revids = sorted(
        {int(row["revid"]) for row in val + test}
    )

    cache = fetch_scores(
        config,
        revids,
        args.models,
        Path(args.cache),
        workers=args.workers,
    )
    cache_models = cache.get("models", {})

    def ensemble_scores(part: list[dict]) -> np.ndarray:
        bundles = [row_to_bundle(row) for row in part]
        _logits, scores = score_bundles(model, thresholds.calibration, bundles)
        return scores

    val_scores = ensemble_scores(val)
    test_scores = ensemble_scores(test)
    y_val = np.asarray([int(row["label"]) for row in val], dtype=float)
    y_test = np.asarray([int(row["label"]) for row in test], dtype=float)

    model_arrays_val: dict[str, np.ndarray] = {}
    model_arrays_test: dict[str, np.ndarray] = {}
    coverage: dict[str, int] = {}
    for name in args.models:
        entry = cache_models.get(name, {})
        model_arrays_val[name] = _score_map(entry, val)
        model_arrays_test[name] = _score_map(entry, test)
        coverage[name] = int(np.isfinite(model_arrays_test[name]).sum())

    common_test = np.ones(len(test), dtype=bool)
    common_val = np.ones(len(val), dtype=bool)
    for name in args.models:
        common_test &= np.isfinite(model_arrays_test[name])
        common_val &= np.isfinite(model_arrays_val[name])

    ranking = {
        "ensemble": {
            "average_precision": average_precision(
                y_test[common_test], test_scores[common_test]
            ),
            "roc_auc": roc_auc(y_test[common_test], test_scores[common_test]),
        }
    }
    for name in args.models:
        ranking[name] = {
            "average_precision": average_precision(
                y_test[common_test], model_arrays_test[name][common_test]
            ),
            "roc_auc": roc_auc(
                y_test[common_test], model_arrays_test[name][common_test]
            ),
        }

    operating_points = {
        "ensemble": _metrics(
            test_scores[common_test],
            y_test[common_test],
            thresholds.effective_auto(config),
        )
    }
    for name in args.models:
        operating_points[name] = _metrics(
            model_arrays_test[name][common_test],
            y_test[common_test],
            MODEL_THRESHOLDS.get(name, 0.99),
        )

    matched_precision = {}
    for name, val_array, test_array in [
        ("ensemble", val_scores, test_scores),
        *[
            (name, model_arrays_val[name], model_arrays_test[name])
            for name in args.models
        ],
    ]:
        chosen = choose_threshold(
            y_val[common_val],
            val_array[common_val],
            args.target_precision,
            0.0,
        )
        threshold = (
            float(chosen["threshold"])
            if chosen.get("ready")
            else 1.0
        )
        matched_precision[name] = {
            "validation_ready": bool(chosen.get("ready")),
            **_metrics(
                test_array[common_test],
                y_test[common_test],
                threshold,
            ),
        }

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_after": args.test_after,
        "test_rows": len(test),
        "common_test_rows": int(common_test.sum()),
        "common_test_positives": int(y_test[common_test].sum()),
        "common_test_negatives": int((y_test[common_test] == 0).sum()),
        "score_coverage_test": coverage,
        "model_versions": {
            name: cache_models.get(name, {}).get("version")
            for name in args.models
        },
        "ranking": ranking,
        "operating_points": operating_points,
        "matched_precision": matched_precision,
        "models": {
            name: {
                "label": MODEL_LABELS.get(name, name),
                "configured_threshold": MODEL_THRESHOLDS.get(name, 0.99),
            }
            for name in args.models
        },
        "notes": [
            "Scores are compared on rows where every requested Revert Risk model returned a score.",
            "Revisions whose parent revision is unavailable cannot be scored by Lift Wing.",
            "Automoderator additionally skips new pages, bots and users with configured rights; "
            "the comparison isolates the scoring models.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
