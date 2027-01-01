"""Side effects: revert, warn, alert, and audit logging.

Every write is preceded by a fresh read of the page.  The bot never trusts the
recentchanges snapshot for a rollback: if the page has moved on, the action is
abandoned and queued for a human.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .config import Config
from .diff import one_line, strip_wiki_markup
from .errors import SafetyError, WikiError
from .pipeline import ScoredEdit
from .report_page import SuspectPage
from .store import Store
from .types import Decision
from .wiki import MediaWikiClient, bots_template_excluded


@dataclass
class ActionResult:
    ok: bool
    action: str
    detail: str = ""
    error: str = ""


class Executor:
    def __init__(
        self,
        config: Config,
        client: MediaWikiClient,
        store: Store,
        bot_name: str,
    ):
        self.config = config
        self.client = client
        self.store = store
        self.bot_name = bot_name
        self.review_path = config.resolve(config.report.dir) / "review_queue.jsonl"
        self.audit_path = config.resolve(config.report.audit_jsonl)
        self.review_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.suspicious = (
            SuspectPage(
                client,
                config.policy.sus_page,
                config.policy.sus_page_min_interval,
            )
            if config.policy.sus_page_enabled
            else None
        )

    def _audit(self, scored: ScoredEdit, decision: Decision, result: str) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "revid": scored.edit.revid,
            "parentid": scored.edit.parentid,
            "title": scored.edit.title,
            "user": scored.edit.user,
            "edit_timestamp": scored.edit.timestamp,
            "score": round(scored.score, 6),
            "logit": round(scored.logit, 4),
            "action": decision.action,
            "result": result,
            "reasons": decision.reasons,
            "rule_flags": decision.rule_flags,
            "lta_rules": list(decision.lta_rules),
            "threshold": round(decision.threshold, 6),
            "comment": one_line(scored.edit.comment, 160),
            "added": one_line(strip_wiki_markup(scored.diff.added), 240),
            "removed": one_line(strip_wiki_markup(scored.diff.removed), 240),
            "diff_url": (
                f"https://zh.wikipedia.org/w/index.php?diff={scored.edit.revid}"
                f"&oldid={scored.edit.parentid}"
            ),
        }
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _queue_review(self, scored: ScoredEdit, decision: Decision) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "revid": scored.edit.revid,
            "parentid": scored.edit.parentid,
            "title": scored.edit.title,
            "user": scored.edit.user,
            "timestamp": scored.edit.timestamp,
            "comment": one_line(scored.edit.comment, 160),
            "source": "review",
            "score": round(scored.score, 6),
            "reasons": decision.reasons,
            "rule_flags": decision.rule_flags,
            "lta_rules": list(decision.lta_rules),
            "added": one_line(strip_wiki_markup(scored.diff.added), 900),
            "removed": one_line(strip_wiki_markup(scored.diff.removed), 900),
            "added_chars": scored.diff.added_chars,
            "removed_chars": scored.diff.removed_chars,
            "diff_url": (
                f"https://zh.wikipedia.org/w/index.php?diff={scored.edit.revid}"
                f"&oldid={scored.edit.parentid}"
            ),
        }
        with self.review_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def execute(self, scored: ScoredEdit, decision: Decision) -> ActionResult:
        edit = scored.edit
        policy = self.config.policy
        if edit.ns != 0:
            # Defense in depth: the policy layer already requires mainspace,
            # but never write outside namespace 0 even if misconfigured.
            self._audit(scored, decision, "blocked:not_main_namespace")
            return ActionResult(True, "skip", "only main namespace is editable")
        if decision.action in {"skip"}:
            return ActionResult(True, "skip", "no action")
        if decision.action == "review":
            self._queue_review(scored, decision)
            self.store.record_action(
                revid=edit.revid,
                title=edit.title,
                user=edit.user,
                score=scored.score,
                action="review",
                dry_run=True,
                detail=json.dumps(decision.reasons, ensure_ascii=False),
            )
            self._audit(scored, decision, "queued")
            self._record_suspect(scored, decision)
            return ActionResult(True, "review", "queued for human review")
        if decision.action == "alert":
            self._alert(scored, decision)
            self.store.record_action(
                revid=edit.revid,
                title=edit.title,
                user=edit.user,
                score=scored.score,
                action="alert",
                dry_run=True,
                detail=json.dumps(decision.reasons, ensure_ascii=False),
            )
            self._audit(scored, decision, "alerted")
            return ActionResult(True, "alert", "human alert sent")

        if decision.action != "revert":
            return ActionResult(False, decision.action, error="unknown action")

        if policy.dry_run:
            self.store.record_action(
                revid=edit.revid,
                title=edit.title,
                user=edit.user,
                score=scored.score,
                action="revert",
                dry_run=True,
                detail="dry_run",
            )
            self._audit(scored, decision, "dry_run")
            self._record_suspect(scored, decision)
            return ActionResult(True, "revert", "dry-run: would revert")

        try:
            return self._revert(scored, decision)
        except WikiError as exc:
            self.store.record_error(f"revert {edit.title}: {exc}")
            self._audit(scored, decision, f"error:{exc.code or 'wiki'}")
            if exc.code in {"badtoken", "notoken"}:
                self.client._csrf = None
            return ActionResult(False, "revert", error=str(exc))
        except (SafetyError, requests.RequestException) as exc:
            self.store.record_error(f"revert {edit.title}: {exc}")
            self._audit(scored, decision, "error")
            return ActionResult(False, "revert", error=str(exc))

    def _revert(self, scored: ScoredEdit, decision: Decision) -> ActionResult:
        edit = scored.edit
        policy = self.config.policy
        if not self.client.allow_writes:
            raise SafetyError("client is read-only")

        page = self.client.get_page(edit.title)
        if not page:
            self._audit(scored, decision, "stale:missing")
            return ActionResult(False, "revert", error="page missing")
        if int(page.get("lastrevid", 0) or 0) != edit.revid:
            self._audit(scored, decision, "stale:newer_revision")
            return ActionResult(False, "revert", error="page changed; queued")
        if page.get("content") is None:
            return ActionResult(False, "revert", error="current content unavailable")
        for protection in page.get("protection", []):
            if (
                protection.get("type") == "edit"
                and protection.get("level") in {"sysop", "interface"}
            ):
                self._audit(scored, decision, "blocked:page_protection")
                return ActionResult(False, "revert", error="page is protected")
        if bots_template_excluded(page.get("content"), self.bot_name):
            self._audit(scored, decision, "blocked:bots_template")
            return ActionResult(False, "revert", error="page excludes bots")

        parent = self.client.get_revisions([edit.parentid], content=True).get(edit.parentid)
        if not parent or parent.get("content") is None:
            self._audit(scored, decision, "stale:parent_missing")
            return ActionResult(False, "revert", error="parent revision unavailable")

        summary = self.config.policy.revert_summary.format(
            bot=self.bot_name,
            user=edit.user,
            title=edit.title,
            revid=edit.revid,
            score=scored.score,
        )
        method = "undo"
        try:
            if (
                policy.revert_method == "rollback"
                and (policy.rollback_allow_multi or parent.get("user") != edit.user)
            ):
                # Rollback is the normal path: it reverts the latest edit by
                # this user without copying page text.  If the parent is by
                # the same user, use a precise undo instead (one revision).
                result = self.client.rollback(
                    title=edit.title,
                    user=edit.user,
                    summary=summary,
                )
                method = "rollback"
                newrevid = result.get("rollback", {}).get("revid", "")
            else:
                result = self.client.edit(
                    title=edit.title,
                    text=str(parent["content"]),
                    summary=summary,
                    baserevid=edit.revid,
                    bot=True,
                )
                newrevid = result.get("edit", {}).get("newrevid", "")
        except WikiError as exc:
            if exc.code in {"editconflict", "pagedeleted", "protectedpage", "permissiondenied", "badtoken", "notoken"}:
                self._audit(scored, decision, f"blocked:{exc.code}")
                return ActionResult(False, method, error=f"{exc.code}: {exc}")
            raise

        self.store.record_action(
            revid=edit.revid,
            title=edit.title,
            user=edit.user,
            score=scored.score,
            action="rollback" if method == "rollback" else "revert",
            dry_run=False,
            detail=json.dumps(decision.reasons, ensure_ascii=False),
            revert_revid=int(newrevid) if newrevid else None,
        )
        self._audit(scored, decision, f"reverted:{method}")
        self._maybe_warn(scored)
        return ActionResult(
            True,
            method,
            f"reverted {edit.revid} -> {newrevid}",
        )

    def _record_suspect(self, scored: ScoredEdit, decision: Decision) -> None:
        if self.suspicious is None:
            return
        try:
            self.suspicious.append(scored, decision)
        except (WikiError, SafetyError, requests.RequestException) as exc:
            self.store.record_error(f"sus page: {exc}")

    def _maybe_warn(self, scored: ScoredEdit) -> None:
        policy = self.config.policy
        edit = scored.edit
        if not policy.warn or policy.warn_mode == "none":
            return
        # Warnings are for anonymous/temporary editors; registered good-faith
        # users get a revert summary instead of a template.
        if not (edit.is_anon or edit.is_temp or edit.user.startswith("~")):
            return
        now = time.time()
        last = self.store.last_warning(edit.user)
        if last is not None and now - last < policy.warn_cooldown_seconds:
            return
        try:
            if policy.warn_mode == "template":
                if policy.warn_templates:
                    level = self.store.count_warnings(edit.user, 30 * 86_400) + 1
                    template = policy.warn_templates[min(level, len(policy.warn_templates)) - 1]
                else:
                    template = policy.warn_template
                text = template.replace("%s", edit.title)
            else:
                text = (
                    "== 您的編輯已被回退 ==\n"
                    f"您好，您在[[{edit.title}]]的編輯已被自動回退，"
                    "因為系統判斷該編輯可能具有破壞性。若這是誤判，"
                    f"請回退該次回退或在[[User talk:{self.bot_name}]]留言。~~~~\n"
                )
            self.client.add_talk_section(
                user=edit.user,
                text=text,
                summary="自動提醒：疑似破壞性編輯",
            )
            self.store.record_warning(user=edit.user, revid=edit.revid, detail=text[:200])
        except (WikiError, SafetyError, requests.RequestException) as exc:
            self.store.record_error(f"warn {edit.user}: {exc}")

    def _alert(self, scored: ScoredEdit, decision: Decision) -> None:
        edit = scored.edit
        text = (
            f"[zhwiki-vandal-bot] human review required: {edit.title} "
            f"rev {edit.revid} by {edit.user} score={scored.score:.3f} "
            f"reasons={','.join(decision.reasons)} "
            f"https://zh.wikipedia.org/w/index.php?diff={edit.revid}&oldid={edit.parentid}"
        )
        url = self.config.policy.webhook_url
        if not url:
            return
        try:
            requests.post(
                url,
                json={"content": text, "text": text},
                timeout=10,
                headers={"User-Agent": self.config.wiki.user_agent},
            )
        except requests.RequestException as exc:
            self.store.record_error(f"webhook: {exc}")
