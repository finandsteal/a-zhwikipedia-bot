"""The long-running worker.

Usage (dry-run is the default in config.example.toml):

    python -m vandalbot.daemon --config config/config.toml
    python -m vandalbot.daemon --config config/config.toml --once 15

``--once`` scores a recent window and exits; it is the recommended smoke test
before a supervised trial.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time

import requests
import numpy as np
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .actions import Executor
from .cascade import Cascade
from .config import Config, ModelConfig, load_config
from .errors import BotError, ConfigError, ModelError, WikiError
from .features import FeatureBundle
from .pipeline import (
    ScoredEdit,
    build_bundle,
    load_model,
    load_runtime,
    model_exists,
    score_bundles,
)
from .report import write_dashboard
from .safeguards import DecisionEngine
from .store import Store
from .types import Decision, Edit
from .wiki import MediaWikiClient, bots_template_excluded, run_page_disabled

LOG = logging.getLogger("vandalbot")


@dataclass
class PollStats:
    changes: int = 0
    candidates: int = 0
    scored: int = 0
    skipped: int = 0
    actions: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.actions is None:
            self.actions = {}


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class VandalBotDaemon:
    def __init__(self, config: Config):
        self.config = config
        self.bot_name = os.environ.get("ZWVB_BOT_NAME", "BSROrMaybeBot")
        self.bot_groups: tuple[str, ...] = ()
        self.stop_requested = False
        self.write_paused = False
        self._wakeup = threading.Event()
        self._last_feedback_check = 0.0
        self._last_talk_archive_check = 0.0
        self.cascade = Cascade(
            enabled=config.cascade.enabled,
            skip_format=config.cascade.skip_format,
            skip_redirect=config.cascade.skip_redirect,
        )
        self.consecutive_errors = 0
        self._group_cache: dict[str, tuple[str, ...]] = {}
        self._edit_count_cache: dict[str, int | None] = {}
        self.store = Store(config.resolve(config.report.db_path))
        self.client = MediaWikiClient(
            config.wiki,
            config.auth,
            allow_writes=(
                not config.policy.dry_run
                or (
                    config.policy.sus_page_enabled
                    and config.auth.mode != "none"
                )
            ),
        )
        if config.auth.mode != "none":
            info = self.client.whoami()
            self.bot_name = info.get("name", self.bot_name)
            self.bot_groups = tuple(info.get("groups", []))
        self.model = None
        self.gbdt = None
        self.transformer = None
        if config.model.kind == "transformer":
            from .transformer import TransformerModel
            from .lta import LtaMatcher
            self.transformer = TransformerModel.load(config.resolve(config.model.transformer_dir))
            self.thresholds = self.transformer.thresholds
            self.lta = LtaMatcher.from_path(
                config.resolve(config.lta.rules_path), enabled=config.lta.enabled
            )
        elif config.model.kind == "gbdt":
            from .gbdt import GBDTModel
            from .lta import LtaMatcher
            self.gbdt = GBDTModel.load(config.resolve(config.model.gbdt_dir))
            self.thresholds = self.gbdt.thresholds
            self.lta = LtaMatcher.from_path(
                config.resolve(config.lta.rules_path), enabled=config.lta.enabled
            )
        else:
            self.model, self.thresholds, self.lta = load_runtime(config)
        self.ab_model = None
        self.ab_thresholds = None
        self.ab_auto = None
        self.ab_log_path = None
        self.ab_label = None
        self.ab_source = None
        self._shadow_signature_value = None
        if config.ab_test.log_file.strip():
            self.ab_log_path = config.resolve(config.ab_test.log_file)
            self.ab_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._load_shadow_model()
        self.engine = DecisionEngine(
            config,
            self.thresholds,
            self.store,
            self.bot_name,
            self.bot_groups,
        )
        self.executor = Executor(config, self.client, self.store, self.bot_name)
        self.stop_file = config.project_root / "STOP"
        self._loaded_model_signature = self._model_signature()

    # ------------------------------------------------------------------ loop
    def _model_signature(self):
        kind = self.config.model.kind
        if kind == "ensemble":
            ensemble_dir = self.config.resolve(self.config.model.ensemble_dir)
            files = [ensemble_dir / "manifest.json", ensemble_dir / "thresholds.json"]
        elif kind == "dan":
            files = [
                self.config.resolve(self.config.model.path),
                self.config.resolve(self.config.model.thresholds_path),
            ]
        else:
            return None
        signature = []
        for path in files:
            try:
                stat = path.stat()
                signature.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                signature.append((str(path), None, None))
        return tuple(signature)

    def _maybe_reload_model(self) -> None:
        kind = self.config.model.kind
        if kind not in {"dan", "ensemble"}:
            return
        signature = self._model_signature()
        if signature == self._loaded_model_signature:
            return
        try:
            model, thresholds, lta = load_runtime(self.config)
        except Exception as exc:
            LOG.error("model reload failed: %s", exc)
            return
        self.model = model
        self.thresholds = thresholds
        self.lta = lta
        self.engine.thresholds = thresholds
        self._loaded_model_signature = signature
        LOG.info(
            "reloaded model kind=%s auto=%.4f ready=%s",
            kind,
            thresholds.effective_auto(self.config),
            thresholds.ready,
        )

    def _candidate_dir(self) -> Path:
        return self.config.resolve(self.config.ab_test.candidate_dir)

    def _shadow_signature(self):
        candidate = self._candidate_dir()
        manifest = candidate / "manifest.json"
        pending = candidate / "pending.json"
        if manifest.is_file() and pending.is_file():
            try:
                manifest_stat = manifest.stat()
                pending_stat = pending.stat()
                return (
                    "candidate",
                    manifest_stat.st_mtime_ns,
                    manifest_stat.st_size,
                    pending_stat.st_mtime_ns,
                    pending_stat.st_size,
                )
            except OSError:
                return None
        if self.config.ab_test.enabled:
            return ("baseline", self.config.ab_test.label)
        return None

    def _load_shadow_model(self) -> None:
        signature = self._shadow_signature()
        self._shadow_signature_value = signature
        self.ab_model = None
        self.ab_thresholds = None
        self.ab_auto = None
        self.ab_label = None
        self.ab_source = None
        if signature is None:
            return
        try:
            if signature[0] == "candidate":
                model_config = ModelConfig(
                    kind="ensemble",
                    ensemble_dir=self.config.ab_test.candidate_dir,
                )
                model, thresholds = load_model(self.config, model_config)
                auto = max(0.50, float(thresholds.auto))
                label = "candidate"
                source = "candidate"
            else:
                model, thresholds = load_model(
                    self.config, self.config.ab_test.as_model_config()
                )
                base_auto = (
                    self.config.ab_test.auto_threshold
                    if self.config.ab_test.auto_threshold is not None
                    else thresholds.auto
                )
                auto = max(0.50, float(base_auto))
                label = self.config.ab_test.label
                source = "baseline"
        except Exception as exc:
            LOG.error(
                "A/B shadow model failed to load (%s): %s",
                signature[0],
                exc,
            )
            return
        self.ab_model = model
        self.ab_thresholds = thresholds
        self.ab_auto = auto
        self.ab_label = label
        self.ab_source = source
        LOG.info(
            "A/B shadow model loaded source=%s label=%s auto=%.4f ready=%s",
            source,
            label,
            auto,
            thresholds.ready,
        )

    def _maybe_reload_shadow_model(self) -> None:
        if self._shadow_signature() == self._shadow_signature_value:
            return
        self._load_shadow_model()

    def _run_page_stopped(self) -> bool:
        page = self.config.policy.run_page
        if not page:
            return False
        try:
            text = self.client.read_wikitext(page)
        except WikiError as exc:
            LOG.warning("run-page check failed: %s", exc)
            return False
        if run_page_disabled(text):
            LOG.critical("run page %s says stop", page)
            return True
        return False

    def _log_ab(
        self,
        edit: Edit,
        decision: Decision,
        primary_score: float,
        primary_logit: float,
        ab_score: float | None,
        ab_logit: float | None,
    ) -> None:
        log_path = getattr(self, "ab_log_path", None)
        ab_model = getattr(self, "ab_model", None)
        ab_thresholds = getattr(self, "ab_thresholds", None)
        ab_auto = getattr(self, "ab_auto", None)
        if (
            log_path is None
            or ab_model is None
            or ab_thresholds is None
            or ab_auto is None
            or ab_score is None
        ):
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "revid": edit.revid,
            "parentid": edit.parentid,
            "title": edit.title,
            "user": edit.user,
            "edit_timestamp": edit.timestamp,
            "primary_score": round(float(primary_score), 6),
            "primary_logit": round(float(primary_logit), 4),
            "primary_action": decision.action,
            "primary_threshold": round(float(decision.threshold), 6),
            "primary_auto": round(
                float(self.thresholds.effective_auto(self.config)), 6
            ),
            "ab_label": getattr(self, "ab_label", None)
            or self.config.ab_test.label,
            "ab_source": getattr(self, "ab_source", "baseline"),
            "ab_score": round(float(ab_score), 6),
            "ab_logit": (
                round(float(ab_logit), 4) if ab_logit is not None else None
            ),
            "ab_threshold": round(float(ab_auto), 6),
            "ab_ready": bool(ab_thresholds.ready),
            "ab_above_threshold": bool(ab_score >= ab_auto),
            "reasons": list(decision.reasons),
        }
        try:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            LOG.warning("A/B shadow log write failed: %s", exc)

    def _install_signals(self) -> None:
        def handler(signum, _frame):
            LOG.warning("signal %s received; stopping", signum)
            self.stop_requested = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    def run_forever(self, poll_seconds: float = 10.0, dashboard_every: int = 30) -> None:
        self._install_signals()
        watcher = None
        if self.config.feed.mode == "eventstream":
            from .eventstream import RecentChangeWatcher

            watcher = RecentChangeWatcher(self.config, self._wakeup)
            watcher.start()
        LOG.info(
            "starting bot=%s dry_run=%s trial=%s auto=%.4f",
            self.bot_name,
            self.config.policy.dry_run,
            self.config.policy.trial_mode,
            self.thresholds.effective_auto(self.config),
        )
        tick = 0
        while not self.stop_requested:
            self._maybe_reload_model()
            self._maybe_reload_shadow_model()
            if self.stop_file.exists():
                LOG.warning("STOP file present; exiting")
                break
            if tick % 10 == 0 and self._run_page_stopped():
                break
            if (
                self.config.feedback.enabled
                and self.config.feedback.auto_undo
                and time.monotonic() - self._last_feedback_check
                >= self.config.feedback.auto_undo_interval_seconds
            ):
                self._last_feedback_check = time.monotonic()
                try:
                    self._maybe_fix_false_positives()
                except Exception as exc:  # pragma: no cover - defensive
                    LOG.warning("false-positive processing failed: %s", exc)
            if (
                self.config.talk_archive.enabled
                and self.config.talk_archive.users
                and not self.config.policy.dry_run
                and not self.write_paused
                and time.monotonic() - self._last_talk_archive_check
                >= self.config.talk_archive.interval_seconds
            ):
                self._last_talk_archive_check = time.monotonic()
                try:
                    from .talk_archive import TalkArchiver

                    archived = TalkArchiver(
                        self.config, self.client, self.bot_name
                    ).archive_users()
                    if archived:
                        LOG.info("archived %d talk-page sections", archived)
                except Exception as exc:  # pragma: no cover - defensive
                    LOG.warning("talk archive failed: %s", exc)
            now = datetime.now(timezone.utc)
            try:
                stats = self.poll_once(_iso(now), _iso(now - timedelta(seconds=20)))
                self.consecutive_errors = 0
                if stats.candidates:
                    LOG.info(
                        "poll changes=%d candidates=%d actions=%s",
                        stats.changes,
                        stats.candidates,
                        stats.actions,
                    )
                tick += 1
                if tick % dashboard_every == 0:
                    write_dashboard(self.config, self.store, self.thresholds)
            except (WikiError, BotError) as exc:
                self.consecutive_errors += 1
                LOG.error("poll failed (%d): %s", self.consecutive_errors, exc)
                self.store.record_error(f"poll: {exc}")
                if self.consecutive_errors >= self.config.policy.max_consecutive_errors:
                    self.write_paused = True
                    LOG.critical("write pause engaged after repeated errors")
                time.sleep(min(60.0, poll_seconds * self.consecutive_errors))
                continue
            except Exception as exc:  # pragma: no cover - last-resort guard
                self.consecutive_errors += 1
                LOG.exception("unexpected poll failure: %s", exc)
                self.store.record_error(f"unexpected: {exc}")
                time.sleep(min(60.0, poll_seconds * self.consecutive_errors))
                continue
            self._wakeup.wait(poll_seconds)
            self._wakeup.clear()
        if watcher is not None:
            watcher.stop()
        write_dashboard(self.config, self.store, self.thresholds)
        self.store.close()

    def _maybe_fix_false_positives(self) -> int:
        """Undo reverts that an authorized on-wiki /yes report marks as wrong."""
        feedback = self.config.feedback
        if (
            not feedback.enabled
            or not feedback.auto_undo
            or self.config.policy.dry_run
            or self.write_paused
            or not self.client.allow_writes
        ):
            return 0
        from tools.collect_feedback import collect_feedback

        done = 0
        for record in collect_feedback(self.config, client=self.client):
            if str(record.get("template", "")).casefold() != "yes":
                continue
            revid = int(record.get("revid", 0) or 0)
            if not revid or self.store.find_action(revid, "false_positive_undo"):
                continue
            action = self.store.find_revert_action(revid)
            if not action:
                continue
            bot_revid = int(action.get("revert_revid", 0) or 0)
            title = str(action.get("title", "") or "")
            if not bot_revid or not title:
                continue
            try:
                page = self.client.get_page(title)
                if not page or int(page.get("lastrevid", 0) or 0) != bot_revid:
                    continue
                if int(page.get("ns", 0) or 0) not in self.config.policy.namespaces:
                    continue
                if any(
                    protection.get("type") == "edit"
                    and protection.get("level") in {"sysop", "interface"}
                    for protection in page.get("protection", []) or []
                ):
                    continue
                if bots_template_excluded(str(page.get("content") or ""), self.bot_name):
                    continue
                target = self.client.get_revisions([revid], content=True).get(revid)
                if not target or target.get("content") is None:
                    continue
                result = self.client.edit(
                    title=title,
                    text=str(target["content"]),
                    summary=(
                        f"自動撤銷誤判：討論頁 /yes 標記"
                        f"（原回退 {bot_revid}）"
                    ),
                    baserevid=bot_revid,
                    bot=True,
                )
                newrevid = int((result.get("edit") or {}).get("newrevid") or 0)
                self.store.record_action(
                    revid=revid,
                    title=title,
                    user=str(action.get("user", "") or ""),
                    score=float(action.get("score", 0.0) or 0.0),
                    action="false_positive_undo",
                    dry_run=False,
                    detail=json.dumps(
                        {
                            "tagger": record.get("tagged_by", ""),
                            "bot_revid": bot_revid,
                        },
                        ensure_ascii=False,
                    ),
                    revert_revid=newrevid or None,
                )
                done += 1
                LOG.info(
                    "false_positive_undo %s rev=%s -> %s",
                    title,
                    bot_revid,
                    newrevid,
                )
            except (BotError, requests.RequestException) as exc:
                self.store.record_error(f"false_positive_undo {revid}: {exc}")
                LOG.warning("false-positive undo failed for %s: %s", revid, exc)
        return done

    def run_window(self, minutes: int, max_items: int = 1500) -> PollStats:
        if self._run_page_stopped():
            return PollStats()
        now = datetime.now(timezone.utc)
        stats = self.poll_once(
            _iso(now),
            _iso(now - timedelta(minutes=minutes)),
            max_items=max_items,
        )
        write_dashboard(self.config, self.store, self.thresholds)
        return stats

    def _attach_user_groups(self, edits: list[Edit]) -> list[Edit]:
        """Fetch MediaWiki groups once per user, then fail closed on errors."""
        users = list(dict.fromkeys(e.user for e in edits if e.user))
        missing = [
            u
            for u in users
            if u not in self._group_cache or u not in self._edit_count_cache
        ]
        if missing:
            try:
                infos = self.client.get_user_info(missing)
            except WikiError as exc:
                LOG.warning("user-group lookup failed: %s", exc)
                infos = {}
            by_norm = {
                str(info.get("name", name)).replace("_", " ").casefold(): info
                for name, info in infos.items()
            }
            for user in missing:
                info = infos.get(user) or by_norm.get(user.replace("_", " ").casefold())
                if info is not None:
                    self._group_cache[user] = tuple(info.get("groups", []) or ())
                    count = info.get("editcount")
                    self._edit_count_cache[user] = int(count) if count is not None else None
        out: list[Edit] = []
        for edit in edits:
            groups = self._group_cache.get(edit.user)
            edit_count = self._edit_count_cache.get(edit.user)
            out.append(
                replace(
                    edit,
                    groups=groups or (),
                    groups_known=groups is not None,
                    user_edit_count=edit_count,
                )
            )
        return out

    # ------------------------------------------------------------------ poll
    def poll_once(self, start: str, end: str, max_items: int = 1500) -> PollStats:
        stats = PollStats()
        edits: list[Edit] = []
        for rc in self.client.recent_changes(
            start=start,
            end=end,
            namespaces=tuple(self.config.policy.namespaces),
            show="!bot",
            max_items=max_items,
        ):
            stats.changes += 1
            edit = Edit.from_recentchange(rc)
            if edit is None:
                stats.skipped += 1
                continue
            if self.store.is_seen(edit.revid):
                stats.skipped += 1
                continue
            if edit.is_bot:
                stats.skipped += 1
                self.store.mark_seen(edit.revid, action="skip", reasons=["bot"])
                continue
            if edit.tag_set & {t.lower() for t in self.config.policy.ignore_tags}:
                stats.skipped += 1
                self.store.mark_seen(
                    edit.revid, action="skip", reasons=["counter_vandalism_tag"]
                )
                continue
            edits.append(edit)

        if not edits:
            return stats
        edits = self._attach_user_groups(edits)
        # Hard pre-filter: do not even run the model for trusted groups.
        trusted = set(self.config.policy.trusted_groups)
        filtered: list[Edit] = []
        for edit in edits:
            hit = sorted(set(edit.groups) & trusted)
            if hit:
                stats.skipped += 1
                self.store.mark_seen(
                    edit.revid,
                    action="skip",
                    reasons=["trusted_group:" + ",".join(hit)],
                )
                continue
            filtered.append(edit)
        edits = filtered
        stats.candidates = len(edits)
        if not edits:
            return stats

        revids = [e.revid for e in edits]
        parentids = [e.parentid for e in edits if e.parentid]
        revisions = self.client.get_revisions(revids + parentids, content=True)

        bundles: list[FeatureBundle] = []
        contexts: list[tuple[Edit, object, object, object, str, str]] = []
        for edit in edits:
            current = revisions.get(edit.revid)
            if not current or current.get("content") is None:
                stats.skipped += 1
                self.store.mark_seen(edit.revid, action="skip", reasons=["no_content"])
                continue
            old_text = ""
            parent = revisions.get(edit.parentid) if edit.parentid else None
            if edit.parentid:
                if not parent or parent.get("content") is None:
                    stats.skipped += 1
                    self.store.mark_seen(
                        edit.revid, action="skip", reasons=["no_parent_content"]
                    )
                    continue
                old_text = str(parent["content"])
            # Trust revision metadata over the recentchanges snapshot for
            # byte direction/old/new sizes.
            edit = replace(
                edit,
                old_size=int((parent or {}).get("size", edit.old_size) or 0),
                new_size=int(current.get("size", edit.new_size) or 0),
            )
            bundle, diff, lta = build_bundle(
                edit, old_text, str(current["content"]), lta_matcher=self.lta
            )
            new_text = str(current["content"])
            reason = self.cascade.check(edit, old_text, new_text)
            if reason:
                stats.skipped += 1
                self.store.mark_seen(edit.revid, action="skip", reasons=[reason])
                continue
            bundles.append(bundle)
            contexts.append((edit, diff, lta, bundle, old_text, new_text))

        if not bundles:
            return stats

        if self.transformer is not None:
            pairs = [
                self.transformer.predict(edit, old_text, new_text)
                for edit, _diff, _lta, _bundle, old_text, new_text in contexts
            ]
            logits = np.asarray([p[0] for p in pairs])
            scores = np.asarray([p[1] for p in pairs])
        elif self.gbdt is not None:
            pairs = [
                self.gbdt.predict(edit, old_text, new_text)
                for edit, _diff, _lta, _bundle, old_text, new_text in contexts
            ]
            logits = np.asarray([p[0] for p in pairs])
            scores = np.asarray([p[1] for p in pairs])
        else:
            logits, scores = score_bundles(self.model, self.thresholds.calibration, bundles)
        stats.scored = len(bundles)
        ab_logits = None
        ab_scores = None
        ab_model = getattr(self, "ab_model", None)
        ab_thresholds = getattr(self, "ab_thresholds", None)
        if ab_model is not None and ab_thresholds is not None:
            try:
                ab_logits, ab_scores = score_bundles(
                    ab_model, ab_thresholds.calibration, bundles
                )
            except Exception as exc:
                LOG.warning("A/B shadow scoring failed: %s", exc)
        counts = stats.actions or {}
        for index, (
            (edit, diff, lta, bundle, _old, content),
            logit,
            score,
        ) in enumerate(zip(contexts, logits, scores)):
            decision = self.engine.decide(
                edit,
                diff,
                float(score),
                rule_flags=bundle.rule_flags,
                lta=lta,
                page_content=content,
            )
            if self.write_paused and decision.action == "revert":
                decision = Decision(
                    action="review",
                    score=float(score),
                    reasons=decision.reasons + ["write_paused"],
                    rule_flags=decision.rule_flags,
                    lta_rules=decision.lta_rules,
                    threshold=decision.threshold,
                )
            self._log_ab(
                edit,
                decision,
                float(score),
                float(logit),
                float(ab_scores[index]) if ab_scores is not None else None,
                float(ab_logits[index]) if ab_logits is not None else None,
            )
            scored = ScoredEdit(
                edit=edit,
                diff=diff,
                bundle=bundle,
                lta=lta,
                logit=float(logit),
                score=float(score),
            )
            result = self.executor.execute(scored, decision)
            counts[decision.action] = counts.get(decision.action, 0) + 1
            self.store.mark_seen(
                edit.revid,
                score=float(score),
                action=decision.action,
                reasons=decision.reasons,
            )
            if not result.ok and decision.action == "revert":
                self.consecutive_errors += 1
                if self.consecutive_errors >= self.config.policy.max_consecutive_errors:
                    self.write_paused = True
                    LOG.critical("write pause engaged after consecutive revert errors")
            elif result.ok:
                self.consecutive_errors = 0
            LOG.info(
                "%s %.3f %s | %s | %s",
                decision.action,
                score,
                edit.title[:40],
                edit.user,
                ",".join(decision.reasons) or "-",
            )
        stats.actions = counts
        return stats


def check_config(config: Config) -> int:
    problems: list[str] = []
    if config.model.kind == "transformer":
        tdir = config.resolve(config.model.transformer_dir)
        for name in ("model", "thresholds.json"):
            if not (tdir / name).exists():
                problems.append(f"Transformer artifact missing: {tdir / name}")
        try:
            from .transformer import TransformerModel
            TransformerModel.load(tdir)
        except Exception as exc:
            problems.append(str(exc))
    elif config.model.kind == "gbdt":
        gbdt_dir = config.resolve(config.model.gbdt_dir)
        for name in ("model.joblib", "feature_meta.json", "thresholds.json"):
            if not (gbdt_dir / name).is_file():
                problems.append(f"GBDT artifact missing: {gbdt_dir / name}")
        try:
            from .gbdt import GBDTModel
            GBDTModel.load(gbdt_dir)
        except Exception as exc:
            problems.append(str(exc))
    else:
        if not model_exists(config):
            if config.model.kind == "ensemble":
                problems.append(
                    "ensemble artifacts are missing; run tools/build_ensemble.py"
                )
            else:
                problems.append("model artifacts are missing; run tools/train.py")
        try:
            load_runtime(config)
        except (ModelError, ValueError) as exc:
            problems.append(str(exc))
    if config.ab_test.enabled:
        try:
            load_model(config, config.ab_test.as_model_config())
        except Exception as exc:
            problems.append(f"A/B baseline model unavailable: {exc}")
    if config.policy.dry_run is False and config.auth.mode == "none":
        problems.append("write mode requires auth.mode=oauth2 or botpassword")
    if config.policy.trial_mode and not (
        config.policy.canary_pages or config.policy.canary_users
    ):
        problems.append("trial_mode is on but no canary pages/users are configured")
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}")
        return 1
    print("OK: config and model artifacts look usable")
    print(f"  dry_run={config.policy.dry_run} trial={config.policy.trial_mode}")
    print(f"  namespaces={config.policy.namespaces}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="zhwiki neural anti-vandalism worker")
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--once", type=int, metavar="MINUTES",
                        help="score a recent window and exit")
    parser.add_argument("--max-items", type=int, default=1500)
    parser.add_argument("--check", action="store_true", help="validate config/model and exit")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.check:
        return check_config(config)
    try:
        daemon = VandalBotDaemon(config)
    except (BotError, ValueError) as exc:
        print(f"startup failed: {exc}", file=sys.stderr)
        return 2
    if args.once:
        stats = daemon.run_window(args.once, max_items=args.max_items)
        print(
            f"window: changes={stats.changes} candidates={stats.candidates} "
            f"scored={stats.scored} skipped={stats.skipped} actions={stats.actions}"
        )
        daemon.store.close()
        return 0
    daemon.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
