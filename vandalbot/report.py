"""Local dashboard and incident summaries (no on-wiki writes)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import Config
from .store import Store
from .thresholds import Thresholds


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _tail_jsonl(path: Path, limit: int = 20) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if len(rows) > limit:
                rows = rows[-limit:]
    return rows


def render_dashboard(
    config: Config,
    store: Store,
    thresholds: Thresholds,
) -> str:
    now = datetime.now(timezone.utc)
    day = store.counts_since(86_400)
    hour = store.counts_since(3600)
    if config.model.kind == "gbdt":
        metrics_rel = f"{config.model.gbdt_dir}/metrics.json"
    elif config.model.kind == "ensemble":
        metrics_rel = f"{config.model.ensemble_dir}/metrics.json"
    else:
        metrics_rel = "artifacts/metrics.json"
    metrics = _read_json(config.resolve(metrics_rel))
    test = metrics.get("test", {})
    actions = store.recent_actions(30)
    reviews = _tail_jsonl(config.resolve(config.report.dir) / "review_queue.jsonl", 15)
    errors = store.recent_errors(8)

    lines = [
        "# zhwiki-vandal-bot dashboard",
        "",
        f"- generated: {now.isoformat(timespec='seconds')}",
        f"- mode: {'DRY RUN' if config.policy.dry_run else 'WRITE'}"
        f"{' / trial' if config.policy.trial_mode else ''}",
        f"- model ready: {thresholds.ready} "
        f"(auto={thresholds.effective_auto(config):.4f}, "
        f"review={thresholds.effective_review(config):.4f})",
        f"- calibration: a={thresholds.calibration.a:.3f}, "
        f"b={thresholds.calibration.b:.3f}, fitted={thresholds.calibration.fitted}",
        "",
        "## Last hour / 24 hours",
        "",
        f"- actions (1h): {hour or '{}'}",
        f"- actions (24h): {day or '{}'}",
        "",
        "## Model holdout",
        "",
    ]
    if test:
        lines.extend(
            [
                f"- AP: {test.get('average_precision', 0):.4f}",
                f"- ROC-AUC: {test.get('roc_auc', 0):.4f}",
                f"- precision @ auto: {test.get('precision', 0):.4f}",
                f"- recall @ auto: {test.get('recall', 0):.4f}",
                f"- FPR @ auto: {test.get('false_positive_rate', 0):.6f}",
                f"- ECE: {test.get('ece', 0):.4f}",
            ]
        )
    else:
        lines.append("- no metrics.json yet; run tools/train.py")

    lines += ["", "## Recent actions", ""]
    if actions:
        lines.append("| time | action | score | title | user | reasons |")
        lines.append("|---|---|---|---|---|---|")
        for row in actions[:15]:
            lines.append(
                f"| {row['iso']} | {row['action']} | {row['score']:.3f} | "
                f"{row['title'][:40]} | {row['user'][:24]} | {row['detail'][:80]} |"
            )
    else:
        lines.append("_none_")

    lines += ["", "## Review queue (latest)", ""]
    if reviews:
        for row in reviews:
            lines.append(
                f"- {row.get('score', 0):.3f} "
                f"[{row.get('title', '')}]({row.get('diff_url', '')}) "
                f"by {row.get('user', '')} — {', '.join(row.get('reasons', []))}"
            )
    else:
        lines.append("_empty_")

    lines += ["", "## Errors (latest)", ""]
    if errors:
        for row in errors:
            lines.append(f"- {row['ts']:.0f}: {row['message']}")
    else:
        lines.append("_none_")
    lines.append("")
    return "\n".join(lines)


def write_dashboard(config: Config, store: Store, thresholds: Thresholds) -> Path:
    path = config.resolve(config.report.dashboard_md)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_dashboard(config, store, thresholds), encoding="utf-8")
    return path
