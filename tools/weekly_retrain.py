"""Weekly feedback-driven retraining and guarded model promotion.

Intended to run from a weekly Toolforge job:

1. collect misclassification labels from the bot's talk page;
2. merge them into a fresh training dataset;
3. retrain every ensemble member and rebuild the ensemble;
4. promote the new ensemble only if it is ready and does not regress.

The running daemon watches ``artifacts/ensemble/manifest.json`` and reloads it
without a job restart.
"""

from __future__ import annotations

import argparse
import json
import os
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
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient

MEMBER_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("base", ("--seed", "20261114")),
    ("seed1", ("--seed", "1")),
    ("seed2", ("--seed", "2")),
    ("seed3", ("--seed", "3")),
    ("min4", ("--seed", "20261114", "--min-count", "4")),
    ("lr", ("--seed", "20261114", "--lr", "0.002")),
)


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


def build_retrain_dataset(
    config,
    labels: list[dict],
    client: MediaWikiClient,
) -> tuple[Path, dict]:
    feedback = config.feedback
    bot_name = os.environ.get("ZWVB_BOT_NAME", "BSROrMaybeBot").casefold()
    base_path = config.resolve(feedback.retrain_base_dataset)
    out_path = config.resolve(feedback.retrain_dataset)
    rows = _load_jsonl(base_path)
    index = {int(row["revid"]): idx for idx, row in enumerate(rows)}
    stats = {
        "base_rows": len(rows),
        "labels": len(labels),
        "applied": 0,
        "skipped": 0,
        "new_rows": 0,
        "missing": 0,
    }

    raw_ids = [int(record["revid"]) for record in labels]
    infos = client.get_revisions(raw_ids, content=False)
    target_by_raw: dict[int, int] = {}
    for record in labels:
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
    for record in labels:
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
        previous = resolved.get(target)
        if previous is None or str(record.get("tagged_at", "")) >= str(
            previous[1].get("tagged_at", "")
        ):
            resolved[target] = (str(record["label"]), record)

    missing: list[tuple[int, int, str, dict]] = []
    for target, (label, record) in sorted(resolved.items()):
        value = _label_value(label)
        if value is None:
            continue
        source = f"human:feedback_{label}"
        if target in index:
            row = dict(rows[index[target]])
            row["label"] = value
            row["weight"] = feedback.label_weight
            row["source"] = source
            rows[index[target]] = row
        else:
            info = infos[target]
            missing.append((target, value, source, info))
        stats["applied"] += 1

    candidates: list[Candidate] = []
    for target, value, source, info in missing:
        parentid = int(info.get("parentid", 0) or 0)
        user = str(info.get("user", ""))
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
            weight=feedback.label_weight,
        )
        candidates.append(
            Candidate(
                edit=_normalise_edit(edit),
                label=value,
                source=source,
                weight=feedback.label_weight,
            )
        )

    if candidates:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / "feedback_rows.jsonl"
            counts = fetch_and_write(
                client, candidates, out_path=tmp_path, workers=3
            )
            rows.extend(_load_jsonl(tmp_path))
            stats["new_rows"] = counts.get("written", 0)
            stats["missing"] += counts.get("missing", 0) + counts.get("empty", 0)

    _write_jsonl(out_path, rows)
    stats["retrain_rows"] = len(rows)
    return out_path, stats


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _train_members(
    project_root: Path,
    staging: Path,
    dataset_path: Path,
    test_after: str,
) -> None:
    for name, extra in MEMBER_SPECS:
        out = staging / name
        command = [
            sys.executable,
            "-m",
            "tools.train",
            "--data",
            str(dataset_path),
            "--out",
            str(out),
            "--test-after",
            test_after,
            "--quiet",
            *extra,
        ]
        print(f"training member {name}: {' '.join(command[2:])}", flush=True)
        subprocess.run(command, check=True, cwd=str(project_root))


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


def _should_promote(
    candidate: dict,
    current: dict,
    *,
    target_precision: float,
    tolerance: float,
) -> tuple[bool, str]:
    if not candidate.get("ready"):
        return False, "candidate_not_ready"
    test = candidate.get("test", {})
    if float(test.get("precision", 0.0)) < target_precision:
        return False, "candidate_test_precision_below_target"
    if current:
        current_test = current.get("test", {})
        current_val = current.get("val", {})
        candidate_val = candidate.get("val", {})
        if float(test.get("average_precision", 0.0)) + tolerance < float(
            current_test.get("average_precision", 0.0)
        ):
            return False, "test_average_precision_regressed"
        if float(test.get("recall", 0.0)) + tolerance < float(
            current_test.get("recall", 0.0)
        ):
            return False, "test_recall_regressed"
        if float(candidate_val.get("average_precision", 0.0)) + tolerance < float(
            current_val.get("average_precision", 0.0)
        ):
            return False, "validation_average_precision_regressed"
    return True, "promoted"


def _write_report(
    report_dir: Path,
    payload: dict,
) -> None:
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
    args = parser.parse_args(argv)

    config = load_config(args.config)
    feedback = config.feedback
    if not feedback.enabled and not args.labels_file:
        print("feedback retraining is disabled")
        return 0
    project_root = config.project_root
    os.chdir(project_root)

    client = MediaWikiClient(config.wiki, AuthConfig(mode="none"), allow_writes=False)
    labels_path = Path(args.labels_file) if args.labels_file else config.resolve(
        feedback.labels_file
    )
    existing_labels = load_feedback_labels(labels_path) if labels_path.is_file() else []
    if args.labels_file:
        labels = load_feedback_labels(args.labels_file)
    else:
        collected = collect_feedback(config, client=client)
        labels = _merge_label_records(existing_labels, collected)
        write_feedback_labels(labels_path, labels)
    print(f"feedback labels: {len(labels)}", flush=True)
    if len(labels) < feedback.min_feedback_labels:
        print("not enough feedback labels; leaving the model unchanged")
        return 0

    dataset_path, dataset_stats = build_retrain_dataset(config, labels, client)
    print(f"retraining dataset: {dataset_stats}", flush=True)

    staging = config.resolve(feedback.staging_dir)
    if staging.exists():
        shutil.rmtree(staging)
    _train_members(project_root, staging, dataset_path, feedback.test_after)
    member_paths = _repo_member_paths(project_root, staging)
    build_ensemble_main(
        [
            "--data",
            _relative(dataset_path, project_root),
            "--out",
            _relative(staging, project_root),
            "--members",
            *member_paths,
            "--test-after",
            feedback.test_after,
            "--target-precision",
            str(feedback.target_precision),
        ]
    )
    candidate = json.loads(
        (staging / "metrics.json").read_text(encoding="utf-8")
    )
    final = config.resolve(config.model.ensemble_dir)
    current_path = final / "metrics.json"
    current = (
        json.loads(current_path.read_text(encoding="utf-8"))
        if current_path.is_file()
        else {}
    )
    promote, reason = _should_promote(
        candidate,
        current,
        target_precision=feedback.target_precision,
        tolerance=feedback.promotion_tolerance,
    )
    promoted = False
    if promote and not args.no_promote:
        _promote(staging, final, project_root)
        promoted = True
        print("promoted new ensemble", flush=True)
    else:
        if promote and args.no_promote:
            reason = "promotion_disabled_by_flag"
        print(f"not promoted: {reason}", flush=True)

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "labels": len(labels),
        "dataset": dataset_stats,
        "promoted": promoted,
        "reason": reason,
        "candidate": candidate,
        "current": current,
        "staging": _relative(staging, project_root),
    }
    _write_report(config.resolve(config.report.dir), payload)
    print(
        f"retrain done: promoted={promoted} reason={reason} "
        f"test_AP={candidate.get('test', {}).get('average_precision', 0):.4f} "
        f"test_P={candidate.get('test', {}).get('precision', 0):.4f} "
        f"test_R={candidate.get('test', {}).get('recall', 0):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
