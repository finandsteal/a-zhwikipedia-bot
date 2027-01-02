"""Monthly feedback-driven retraining with per-month quality gating.

1. collect misclassification labels from the bot's talk page;
2. resolve them to complete training rows;
3. evaluate each calendar month with a probe model, keeping only months that
   improve validation AP;
4. archive accepted months under ``data/feedback/`` and rejected months under
   ``data/feedback_rejected/``;
5. retrain the 6-member ensemble on the base dataset plus accepted months;
6. promote only if the strict update check passes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from tools.build_dataset import Candidate, fetch_and_write, _normalise_edit
from tools.build_ensemble import main as build_ensemble_main
from tools.collect_feedback import (
    collect_feedback,
    load_feedback_labels,
    write_feedback_labels,
)
from vandalbot.config import AuthConfig, load_config
from vandalbot.live_ab import (
    collect_auto_live_labels,
    compare_live_ab,
    evaluate_live_ab,
    label_records,
    load_shadow_records,
)
from vandalbot.types import Edit, parse_timestamp
from vandalbot.update_check import compare_models
from vandalbot.wiki import MediaWikiClient

MEMBER_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("base", ("--seed", "20261114")),
    ("seed1", ("--seed", "1")),
    ("seed2", ("--seed", "2")),
    ("seed3", ("--seed", "3")),
    ("min4", ("--seed", "20261114", "--min-count", "4")),
    ("lr", ("--seed", "20261114", "--lr", "0.002")),
)

PROBE_SEED = 20261114
MONTH_FILE_RE = re.compile(r"^\d{4}-\d{2}\.jsonl$")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _merge_label_records(existing: list[dict], current: list[dict]) -> list[dict]:
    by_revid = {
        int(record["revid"]): record
        for record in existing
        if record.get("revid") is not None
    }
    for record in current:
        if record.get("revid") is None:
            continue
        revid = int(record["revid"])
        previous = by_revid.get(revid)
        if previous is None or str(record.get("tagged_at", "")) >= str(
            previous.get("tagged_at", "")
        ):
            by_revid[revid] = record
    return [by_revid[revid] for revid in sorted(by_revid)]


def _label_value(label: str) -> int | None:
    if label == "bad":
        return 1
    if label == "good":
        return 0
    return None


def _month_of(record: dict) -> str:
    text = str(record.get("tagged_at", ""))
    month = text[:7]
    if (
        len(month) == 7
        and month[4] == "-"
        and month[:4].isdigit()
        and month[5:].isdigit()
    ):
        return month
    return ""


def _label_source(record: dict, label: str) -> str:
    origin = str(record.get("source") or "talk_feedback")
    if origin == "talk_feedback":
        return f"human:feedback_{label}"
    return f"{origin}:feedback_{label}"


def _label_weight(record: dict, default: float) -> float:
    try:
        value = float(record.get("weight", default))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def group_labels_by_month(labels: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for record in labels:
        month = _month_of(record)
        if not month:
            continue
        groups.setdefault(month, []).append(record)
    return groups


def resolve_feedback(
    config,
    labels: list[dict],
    client: MediaWikiClient,
) -> tuple[list[dict], dict[int, dict], dict[int, str], dict]:
    """Resolve raw label records to complete dataset rows, once per run."""
    feedback = config.feedback
    bot_name = os.environ.get("ZWVB_BOT_NAME", "BSROrMaybeBot").casefold()
    base_rows = _load_jsonl(config.resolve(feedback.retrain_train_dataset))
    val_rows = _load_jsonl(config.resolve(feedback.retrain_val_dataset))
    test_rows = _load_jsonl(config.resolve(feedback.retrain_test_dataset))
    holdout_ids = {
        int(row["revid"])
        for row in val_rows + test_rows
        if row.get("revid") is not None
    }
    index = {
        int(row["revid"]): idx
        for idx, row in enumerate(base_rows)
        if row.get("revid") is not None
    }
    stats = {
        "base_rows": len(base_rows),
        "val_rows": len(val_rows),
        "test_rows": len(test_rows),
        "holdout_targets": 0,
        "labels": len(labels),
        "applied": 0,
        "skipped": 0,
        "new_rows": 0,
        "missing": 0,
    }

    raw_ids = [
        int(record["revid"])
        for record in labels
        if record.get("revid") is not None
    ]
    infos = client.get_revisions(raw_ids, content=False) if raw_ids else {}
    target_by_raw: dict[int, int] = {}
    for record in labels:
        if record.get("revid") is None:
            continue
        revid = int(record["revid"])
        info = infos.get(revid)
        if not info:
            continue
        target = revid
        if str(info.get("user", "")).casefold() == bot_name:
            parentid = int(info.get("parentid", 0) or 0)
            if parentid:
                target = parentid
        target_by_raw[revid] = target

    missing_targets = sorted(
        {target for target in target_by_raw.values() if target not in infos}
    )
    if missing_targets:
        infos.update(client.get_revisions(missing_targets, content=False))

    resolved: dict[int, tuple[str, dict]] = {}
    holdout_targets: set[int] = set()
    for record in labels:
        if record.get("revid") is None:
            continue
        value = _label_value(str(record.get("label", "")))
        if value is None:
            stats["skipped"] += 1
            continue
        target = target_by_raw.get(int(record["revid"]))
        if target is None:
            stats["missing"] += 1
            continue
        info = infos.get(target)
        if not info:
            stats["missing"] += 1
            continue
        if int(info.get("ns", 0) or 0) != 0:
            stats["skipped"] += 1
            continue
        if str(info.get("user", "")).casefold() == bot_name:
            stats["skipped"] += 1
            continue
        if target in holdout_ids:
            holdout_targets.add(target)
            continue
        previous = resolved.get(target)
        if previous is None or str(record.get("tagged_at", "")) >= str(
            previous[1].get("tagged_at", "")
        ):
            resolved[target] = (str(record["label"]), record)
    stats["holdout_targets"] = len(holdout_targets)

    candidates: list[Candidate] = []
    for target, (label, _record) in sorted(resolved.items()):
        if target in index:
            continue
        info = infos.get(target)
        if not info:
            continue
        value = _label_value(label)
        if value is None:
            continue
        parentid = int(info.get("parentid", 0) or 0)
        user = str(info.get("user", ""))
        source = _label_source(_record, label)
        weight = _label_weight(_record, feedback.label_weight)
        edit = Edit(
            revid=target,
            parentid=parentid,
            title=str(info.get("title", "")),
            user=user,
            timestamp=str(info.get("timestamp", "")),
            comment=str(info.get("comment", "")),
            tags=tuple(info.get("tags", []) or ()),
            old_size=0,
            new_size=int(info.get("size", 0) or 0),
            ns=int(info.get("ns", 0) or 0),
            pageid=int(info.get("pageid", 0) or 0),
            is_new=parentid == 0,
            is_minor=bool(info.get("is_minor", False)),
            is_anon=bool(info.get("is_anon", False)),
            is_temp=user.startswith("~"),
            is_bot=bool(info.get("is_bot", False)),
            source=source,
            label=value,
            weight=weight,
        )
        candidates.append(
            Candidate(
                edit=_normalise_edit(edit),
                label=value,
                source=source,
                weight=weight,
            )
        )

    fetched_rows: dict[int, dict] = {}
    if candidates:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / "feedback_rows.jsonl"
            counts = fetch_and_write(
                client, candidates, out_path=tmp_path, workers=3
            )
            for row in _load_jsonl(tmp_path):
                if row.get("revid") is not None:
                    fetched_rows[int(row["revid"])] = row
            stats["new_rows"] = counts.get("written", 0)
            stats["missing"] += counts.get("missing", 0) + counts.get("empty", 0)

    rows_by_target: dict[int, dict] = {}
    month_by_target: dict[int, str] = {}
    for target, (label, record) in sorted(resolved.items()):
        value = _label_value(label)
        if value is None:
            continue
        source = _label_source(record, label)
        weight = _label_weight(record, feedback.label_weight)
        if target in index:
            row = dict(base_rows[index[target]])
            row["label"] = value
            row["weight"] = weight
            row["source"] = source
        else:
            fetched = fetched_rows.get(target)
            if fetched is None:
                stats["missing"] += 1
                continue
            row = dict(fetched)
            row["label"] = value
            row["weight"] = weight
            row["source"] = source
        rows_by_target[target] = row
        month_by_target[target] = _month_of(record)
    stats["applied"] = len(rows_by_target)
    return base_rows, rows_by_target, month_by_target, stats


def rows_for_months(
    base_rows: list[dict],
    rows_by_target: dict[int, dict],
    month_by_target: dict[int, str],
    months: set[str],
) -> list[dict]:
    rows = [dict(row) for row in base_rows]
    index = {
        int(row["revid"]): idx
        for idx, row in enumerate(rows)
        if row.get("revid") is not None
    }
    for target in sorted(
        target for target, month in month_by_target.items() if month in months
    ):
        row = dict(rows_by_target[target])
        if target in index:
            rows[index[target]] = row
        else:
            index[target] = len(rows)
            rows.append(row)
    return rows


def select_months(
    months: list[str],
    probe,
    min_improvement: float,
) -> tuple[list[str], dict[str, dict], float]:
    """Greedily accept months that improve the probe's validation AP."""
    baseline = probe(set())
    accepted: list[str] = []
    results: dict[str, dict] = {}
    reference = baseline
    for month in sorted(months):
        candidate_ap = probe(set(accepted) | {month})
        delta = candidate_ap - reference
        keep = delta >= min_improvement
        if keep:
            accepted.append(month)
            reference = candidate_ap
        results[month] = {
            "accepted": keep,
            "probe_val_ap": candidate_ap,
            "delta": delta,
        }
    return accepted, results, baseline


def _train_probe(
    project_root: Path,
    train_path: Path,
    val_path: Path,
    test_path: Path,
    out_dir: Path,
) -> float:
    command = [
        sys.executable,
        "-m",
        "tools.train",
        "--train-data",
        str(train_path),
        "--val-data",
        str(val_path),
        "--test-data",
        str(test_path),
        "--out",
        str(out_dir),
        "--seed",
        str(PROBE_SEED),
        "--quiet",
    ]
    result = subprocess.run(
        command,
        cwd=str(project_root),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"month probe failed for {train_path}")
    metrics = json.loads(
        (out_dir / "metrics.json").read_text(encoding="utf-8")
    )
    return float(metrics["val"]["average_precision"])


def evaluate_months(
    project_root: Path,
    base_rows: list[dict],
    rows_by_target: dict[int, dict],
    month_by_target: dict[int, str],
    months: list[str],
    val_path: Path,
    test_path: Path,
    min_improvement: float,
) -> tuple[list[str], dict[str, dict], float]:
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        def probe(selected: set[str]) -> float:
            label = "_".join(sorted(selected)) if selected else "baseline"
            dataset = tmpdir / f"{label}.jsonl"
            out = tmpdir / f"{label}_out"
            _write_jsonl(
                dataset,
                rows_for_months(base_rows, rows_by_target, month_by_target, selected),
            )
            return _train_probe(project_root, dataset, val_path, test_path, out)

        return select_months(months, probe, min_improvement)


def _archive_months(
    archive_dir: Path,
    rejected_dir: Path,
    month_labels: dict[str, list[dict]],
    accepted_months: set[str],
    evaluation: dict[str, dict],
) -> None:
    for directory in (archive_dir, rejected_dir):
        directory.mkdir(parents=True, exist_ok=True)
        for path in directory.iterdir():
            if path.is_file() and MONTH_FILE_RE.match(path.name):
                path.unlink()
    for month, records in sorted(month_labels.items()):
        target = archive_dir if month in accepted_months else rejected_dir
        ordered = sorted(
            records,
            key=lambda record: int(record.get("revid", 0) or 0),
        )
        write_feedback_labels(target / f"{month}.jsonl", ordered)
    status = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "months": {
            month: {
                **evaluation.get(month, {}),
                "labels": len(records),
            }
            for month, records in sorted(month_labels.items())
        },
    }
    (archive_dir / "status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _train_members(
    project_root: Path,
    staging: Path,
    train_path: Path,
    val_path: Path,
    test_path: Path,
) -> None:
    for name, extra in MEMBER_SPECS:
        out = staging / name
        command = [
            sys.executable,
            "-m",
            "tools.train",
            "--train-data",
            str(train_path),
            "--val-data",
            str(val_path),
            "--test-data",
            str(test_path),
            "--out",
            str(out),
            "--quiet",
            *extra,
        ]
        print(f"training member {name}", flush=True)
        subprocess.run(command, check=True, cwd=str(project_root))


def _current_auto_threshold(final: Path) -> float | None:
    path = final / "thresholds.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        value = float(data.get("auto"))
    except (TypeError, ValueError):
        return None
    return value if 0.0 <= value <= 1.0 else None


def _repo_member_paths(project_root: Path, staging: Path) -> list[str]:
    return [
        _relative(staging / name, project_root)
        for name, _extra in MEMBER_SPECS
    ]


def _rewrite_member_paths(
    directory: Path,
    old_prefix: str,
    new_prefix: str,
) -> None:
    for name in ("manifest.json", "metrics.json"):
        path = directory / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        members = data.get("members", [])
        if not isinstance(members, list):
            continue
        for entry in members:
            if not isinstance(entry, dict):
                continue
            member_path = str(entry.get("path", ""))
            if member_path == old_prefix:
                entry["path"] = new_prefix
            elif member_path.startswith(old_prefix + "/"):
                entry["path"] = new_prefix + member_path[len(old_prefix):]
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def _promote(staging: Path, final: Path, project_root: Path) -> None:
    old_prefix = _relative(staging, project_root)
    new_prefix = _relative(final, project_root)
    _rewrite_member_paths(staging, old_prefix, new_prefix)
    backup = final.parent / ".ensemble_previous"
    if backup.exists():
        shutil.rmtree(backup)
    moved_old = False
    try:
        if final.exists():
            final.rename(backup)
            moved_old = True
        staging.rename(final)
    except Exception:
        if not final.exists() and moved_old and backup.exists():
            backup.rename(final)
        raise


def _candidate_dir(config) -> Path:
    return config.resolve(config.ab_test.candidate_dir)


def _stage_candidate(
    staging: Path,
    candidate_dir: Path,
    project_root: Path,
    metadata: dict,
) -> None:
    if candidate_dir.exists():
        raise RuntimeError(f"candidate already exists: {candidate_dir}")
    old_prefix = _relative(staging, project_root)
    new_prefix = _relative(candidate_dir, project_root)
    _rewrite_member_paths(staging, old_prefix, new_prefix)
    (staging / "pending.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    candidate_dir.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(candidate_dir)


def _load_pending_candidate(config) -> dict | None:
    candidate = _candidate_dir(config)
    pending = candidate / "pending.json"
    manifest = candidate / "manifest.json"
    if not pending.is_file() or not manifest.is_file():
        if candidate.exists():
            raise RuntimeError(
                f"candidate directory is incomplete: {candidate}"
            )
        return None
    try:
        metadata = json.loads(pending.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"could not read pending candidate: {exc}") from exc
    return {"directory": candidate, "metadata": metadata}


def _write_candidate_report(report_dir: Path, payload: dict) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "candidate_live_ab.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (report_dir / "candidate_live_ab_history.jsonl").open(
        "a", encoding="utf-8"
    ) as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _resolve_pending_candidate(
    config,
    client: MediaWikiClient,
    report_dir: Path,
    *,
    no_promote: bool = False,
    now: datetime | None = None,
) -> dict | None:
    pending = _load_pending_candidate(config)
    if pending is None:
        return None
    candidate_dir: Path = pending["directory"]
    metadata = pending["metadata"]
    now_dt = now or datetime.now(timezone.utc)
    created_raw = metadata.get("created_at")
    if created_raw:
        created = parse_timestamp(str(created_raw))
    else:
        created = datetime.fromtimestamp(
            (candidate_dir / "pending.json").stat().st_mtime,
            tz=timezone.utc,
        )
    age_days = max(0.0, (now_dt - created).total_seconds() / 86_400)
    report = {
        "evaluated_at": now_dt.isoformat(timespec="seconds"),
        "candidate_created_at": created.isoformat(timespec="seconds"),
        "age_days": round(age_days, 2),
        "offline": metadata,
        "live": {},
        "decision": {
            "promote": False,
            "reason": "candidate_observation_period_not_elapsed",
        },
        "action": "kept",
    }
    if age_days >= config.ab_test.candidate_min_observation_days:
        records = load_shadow_records(
            config.resolve(config.ab_test.log_file),
            label="candidate",
            since=created.isoformat(timespec="seconds"),
        )
        revids = [int(record["revid"]) for record in records]
        revisions = (
            client.get_revisions(revids, content=False) if revids else {}
        )
        labeled = label_records(
            records,
            revisions,
            min_age_days=config.ab_test.candidate_min_label_age_days,
            now=now_dt.timestamp(),
        )
        live_report = evaluate_live_ab(labeled)
        promote, reason = compare_live_ab(
            live_report,
            min_rows=config.ab_test.candidate_min_rows,
            min_positives=config.ab_test.candidate_min_positives,
            min_improvement=config.ab_test.candidate_min_improvement,
            auc_tolerance=config.ab_test.candidate_auc_tolerance,
        )
        report["live"] = live_report
        report["decision"] = {"promote": promote, "reason": reason}
        if not promote and reason == "insufficient_live_labels":
            if age_days < config.ab_test.candidate_max_observation_days:
                _write_candidate_report(report_dir, report)
                print(
                    "candidate kept: insufficient_live_labels",
                    flush=True,
                )
                return report
            report["decision"]["reason"] = "live_labels_insufficient_timeout"
        if no_promote:
            report["action"] = "kept"
            report["decision"]["reason"] = "promotion_disabled_by_flag"
            _write_candidate_report(report_dir, report)
            print("candidate kept: promotion_disabled_by_flag", flush=True)
            return report
        if promote:
            metrics_path = candidate_dir / "metrics.json"
            if metrics_path.is_file():
                metrics = json.loads(
                    metrics_path.read_text(encoding="utf-8")
                )
                metrics["live_ab"] = live_report
                metrics["live_ab_decision"] = reason
                metrics_path.write_text(
                    json.dumps(metrics, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            final = config.resolve(config.model.ensemble_dir)
            _promote(candidate_dir, final, config.project_root)
            pending_final = final / "pending.json"
            if pending_final.is_file():
                pending_final.unlink()
            report["action"] = "promoted"
        else:
            shutil.rmtree(candidate_dir)
            report["action"] = "rejected"
    _write_candidate_report(report_dir, report)
    print(
        f"candidate {report['action']}: {report['decision']['reason']}",
        flush=True,
    )
    return report


def _write_report(report_dir: Path, payload: dict) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "retrain.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (report_dir / "retrain_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument(
        "--labels-file",
        help="use this feedback JSONL instead of collecting from the talk page",
    )
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument(
        "--candidate-only",
        action="store_true",
        help="only evaluate/promote the pending live-A/B candidate",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    feedback = config.feedback
    project_root = config.project_root
    os.chdir(project_root)
    report_dir = config.resolve(config.report.dir)
    client = MediaWikiClient(config.wiki, AuthConfig(mode="none"), allow_writes=False)
    candidate_evaluation = _resolve_pending_candidate(
        config, client, report_dir, no_promote=args.no_promote
    )
    if args.candidate_only:
        return 0
    if not feedback.enabled and not args.labels_file:
        print("feedback retraining is disabled")
        return 0
    if (
        candidate_evaluation is not None
        and candidate_evaluation.get("action") == "kept"
    ):
        print(
            "pending candidate is still being observed; leaving model unchanged",
            flush=True,
        )
        return 0
    labels_path = (
        Path(args.labels_file)
        if args.labels_file
        else config.resolve(feedback.labels_file)
    )
    existing_labels = load_feedback_labels(labels_path) if labels_path.is_file() else []
    if args.labels_file:
        labels = load_feedback_labels(args.labels_file)
    else:
        collected = collect_feedback(config, client=client)
        labels = _merge_label_records(existing_labels, collected)
        write_feedback_labels(labels_path, labels)
    human_labels = labels
    auto_labels: list[dict] = []
    if feedback.auto_live_enabled and not args.labels_file:
        try:
            auto_labels = collect_auto_live_labels(config, client)
        except Exception as exc:
            print(f"auto live labels failed: {exc}", flush=True)
        if auto_labels:
            labels = _merge_label_records(labels, auto_labels)
    print(
        f"feedback labels: total={len(labels)} "
        f"human={len(human_labels)} auto={len(auto_labels)}",
        flush=True,
    )
    if len(labels) < feedback.min_feedback_labels:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "labels": len(labels),
            "human_labels": len(human_labels),
            "auto_labels": len(auto_labels),
            "promoted": False,
            "reason": "not_enough_feedback_labels",
            "months": {},
            "accepted_months": [],
            "rejected_months": [],
        }
        _write_report(report_dir, payload)
        print("not enough feedback labels; leaving the model unchanged")
        return 0

    base_rows, rows_by_target, month_by_target, dataset_stats = resolve_feedback(
        config, labels, client
    )
    print(f"resolved feedback: {dataset_stats}", flush=True)
    month_labels = group_labels_by_month(labels)
    all_months = sorted(month_labels)
    resolved_months = sorted({month for month in month_by_target.values() if month})
    val_path = config.resolve(feedback.retrain_val_dataset)
    test_path = config.resolve(feedback.retrain_test_dataset)
    accepted_list, evaluation, baseline_probe = evaluate_months(
        project_root,
        base_rows,
        rows_by_target,
        month_by_target,
        resolved_months,
        val_path,
        test_path,
        feedback.month_min_improvement,
    )
    accepted_months = set(accepted_list) & set(all_months)
    for month in all_months:
        if month not in evaluation:
            evaluation[month] = {
                "accepted": False,
                "probe_val_ap": None,
                "delta": None,
                "reason": "no_resolved_rows",
            }

    _archive_months(
        config.resolve(feedback.archive_dir),
        config.resolve(feedback.rejected_archive_dir),
        month_labels,
        accepted_months,
        evaluation,
    )
    print(
        f"months accepted={sorted(accepted_months)} "
        f"rejected={sorted(set(all_months) - accepted_months)}",
        flush=True,
    )

    if not accepted_months:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "labels": len(labels),
            "human_labels": len(human_labels),
            "auto_labels": len(auto_labels),
            "dataset": dataset_stats,
            "baseline_probe_val_ap": baseline_probe,
            "months": evaluation,
            "accepted_months": [],
            "rejected_months": all_months,
            "promoted": False,
            "reason": "no_accepted_months",
        }
        _write_report(report_dir, payload)
        print("no month improved the probe model; leaving the model unchanged")
        return 0

    final_rows = rows_for_months(
        base_rows, rows_by_target, month_by_target, accepted_months
    )
    dataset_path = config.resolve(feedback.retrain_dataset)
    _write_jsonl(dataset_path, final_rows)
    dataset_stats["retrain_rows"] = len(final_rows)
    dataset_stats["accepted_targets"] = sum(
        1
        for target in month_by_target
        if month_by_target[target] in accepted_months
    )
    print(f"retraining dataset: {dataset_stats}", flush=True)

    staging = config.resolve(feedback.staging_dir)
    if staging.exists():
        shutil.rmtree(staging)
    _train_members(project_root, staging, dataset_path, val_path, test_path)
    member_paths = _repo_member_paths(project_root, staging)
    final = config.resolve(config.model.ensemble_dir)
    auto_threshold = (
        _current_auto_threshold(final)
        if feedback.preserve_auto_threshold
        else None
    )
    ensemble_args = [
        "--train-data",
        _relative(dataset_path, project_root),
        "--val-data",
        _relative(val_path, project_root),
        "--test-data",
        _relative(test_path, project_root),
        "--out",
        _relative(staging, project_root),
        "--members",
        *member_paths,
        "--target-precision",
        str(feedback.target_precision),
        "--min-recall",
        str(feedback.min_recall),
    ]
    if auto_threshold is not None:
        ensemble_args += ["--auto-threshold", str(auto_threshold)]
    build_ensemble_main(ensemble_args)
    candidate = json.loads((staging / "metrics.json").read_text(encoding="utf-8"))
    current_path = final / "metrics.json"
    current = (
        json.loads(current_path.read_text(encoding="utf-8"))
        if current_path.is_file()
        else {}
    )
    decision = compare_models(
        candidate,
        current,
        target_precision=feedback.target_precision,
        tolerance=feedback.promotion_tolerance,
        min_improvement=feedback.min_improvement,
    )
    offline_reason = decision.reason
    promoted = False
    staged_candidate = False
    candidate_dir = _candidate_dir(config)
    if decision.promote and not args.no_promote:
        metadata = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "label": "candidate",
            "offline_reason": offline_reason,
            "candidate": candidate,
            "current": current,
            "accepted_months": sorted(accepted_months),
        }
        _stage_candidate(staging, candidate_dir, project_root, metadata)
        staged_candidate = True
        reason = "staged_for_live_ab"
        print("staged new candidate for live A/B", flush=True)
    else:
        if decision.promote and args.no_promote:
            reason = "promotion_disabled_by_flag"
        else:
            reason = offline_reason
        print(f"not staged/promoted: {reason}", flush=True)

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "labels": len(labels),
        "human_labels": len(human_labels),
        "auto_labels": len(auto_labels),
        "dataset": dataset_stats,
        "baseline_probe_val_ap": baseline_probe,
        "months": evaluation,
        "accepted_months": sorted(accepted_months),
        "rejected_months": sorted(set(all_months) - accepted_months),
        "auto_threshold": auto_threshold,
        "preserve_auto_threshold": feedback.preserve_auto_threshold,
        "staged_candidate": staged_candidate,
        "offline_reason": offline_reason,
        "promoted": promoted,
        "reason": reason,
        "candidate": candidate,
        "current": current,
        "candidate_evaluation": candidate_evaluation,
        "staging": (
            _relative(candidate_dir, project_root)
            if staged_candidate
            else _relative(staging, project_root)
        ),
    }
    _write_report(report_dir, payload)
    print(
        f"retrain done: staged={staged_candidate} promoted={promoted} "
        f"reason={reason} "
        f"test_AP={candidate.get('test', {}).get('average_precision', 0):.4f} "
        f"test_P={candidate.get('test', {}).get('precision', 0):.4f} "
        f"test_R={candidate.get('test', {}).get('recall', 0):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
