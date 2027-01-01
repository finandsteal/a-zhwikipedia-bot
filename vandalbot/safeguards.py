"""Independent safety gates in front of every write.

The model produces a score; this module decides whether that score is even
allowed to become an action.  Every gate fails closed (review/skip), never
open.  The gates are deliberately redundant: a model bug, a stale threshold,
or a compromised config should still not produce an unchecked revert.
"""

from __future__ import annotations

import fnmatch
import re
import time
from dataclasses import dataclass

from .config import Config
from .diff import DiffText
from .lta import LtaMatch
from .sections import is_maintenance_comment, is_redirect
from .store import Store
from .thresholds import Thresholds
from .types import Decision, Edit
from .wiki import bots_template_excluded


def _norm_title(title: str) -> str:
    return (title or "").replace("_", " ").strip()


def _match_title(title: str, patterns: list[str]) -> bool:
    target = _norm_title(title)
    return any(fnmatch.fnmatchcase(target, _norm_title(p)) for p in patterns)


def _match_user(user: str, patterns: list[str]) -> bool:
    target = (user or "").casefold()
    return any(fnmatch.fnmatchcase(target, p.casefold()) for p in patterns)


@dataclass
class DecisionEngine:
    config: Config
    thresholds: Thresholds
    store: Store | None
    bot_name: str
    bot_groups: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        try:
            self._revert_re = re.compile(self.config.policy.revert_comment_regex)
        except re.error as exc:
            raise ValueError(f"invalid policy.revert_comment_regex: {exc}") from exc

    # ------------------------------------------------------------------ gates
    def is_canary(self, edit: Edit) -> bool:
        return _match_title(edit.title, self.config.policy.canary_pages) or _match_user(
            edit.user, self.config.policy.canary_users
        )

    def _rate_limit_reason(self) -> str | None:
        if self.store is None:
            return None
        limits = (
            ("minute", 60, self.config.policy.max_reverts_per_minute),
            ("hour", 3600, self.config.policy.max_reverts_per_hour),
            ("day", 86_400, self.config.policy.max_reverts_per_day),
        )
        for label, window, limit in limits:
            if self.store.count_actions(window) >= limit:
                return f"rate_limit_{label}"
        return None

    def decide(
        self,
        edit: Edit,
        diff: DiffText,
        score: float,
        *,
        rule_flags: tuple[str, ...] = (),
        lta: LtaMatch | None = None,
        page_content: str | None = None,
        page_protection: list[dict] | None = None,
    ) -> Decision:
        policy = self.config.policy
        lta = lta or LtaMatch()
        reasons: list[str] = []
        lta_rules = lta.rule_ids
        auto = self.thresholds.effective_auto(self.config)
        review = self.thresholds.effective_review(self.config)

        def result(action: str, *more: str) -> Decision:
            return Decision(
                action=action,
                score=float(score),
                reasons=reasons + list(more),
                rule_flags=list(rule_flags),
                lta_rules=lta_rules,
                threshold=auto,
            )

        if not policy.enabled:
            return result("skip", "disabled")
        if edit.ns not in policy.namespaces:
            return result("skip", "namespace")
        if edit.is_bot:
            return result("skip", "bot_edit")
        if policy.trusted_groups:
            if not edit.groups_known:
                # Fail closed: if the group lookup failed we do not know
                # whether this is an extended-confirmed editor or a bot.
                return result("review", "user_groups_unknown")
            trusted = sorted(set(edit.groups) & set(policy.trusted_groups))
            if trusted:
                return result("skip", "trusted_group:" + ",".join(trusted))
        if edit.user == self.bot_name:
            return result("skip", "self_edit")
        if edit.tag_set & {t.lower() for t in policy.ignore_tags}:
            return result("skip", "counter_vandalism_tag")
        if self._revert_re.search(edit.comment or ""):
            return result("skip", "revert_summary")
        if _match_title(edit.title, policy.whitelist_pages):
            return result("skip", "page_whitelisted")
        if _match_user(edit.user, policy.whitelist_users):
            return result("skip", "user_whitelisted")
        if policy.report_page and _norm_title(edit.title) == _norm_title(policy.report_page):
            return result("skip", "report_page")
        if policy.sus_page_enabled and _norm_title(edit.title) == _norm_title(policy.sus_page):
            return result("skip", "sus_page")
        if diff.changed_chars < policy.min_edit_bytes:
            return result("skip", "too_small")
        if edit.is_new:
            # A page creation has no parent revision to restore.  Deletion /
            # CSD tagging is a separate, admin-visible task; queue it instead.
            return result("review", "new_page_unsupported")
        if bots_template_excluded(page_content, self.bot_name):
            return result("skip", "bots_template")

        # Normal maintenance: redirects, policy summaries, and short-page
        # cleanups should not become automatic reverts.
        if page_content and is_redirect(page_content):
            return result("skip", "new_redirect")
        if is_maintenance_comment(edit.comment):
            return result("review", "maintenance_comment")
        if (
            edit.old_size < 2000
            and diff.removed_chars >= 50
            and not ({"blanking", "threat", "profanity", "spam"} & set(rule_flags))
        ):
            return result("review", "short_page_maintenance")

        if page_protection:
            for protection in page_protection:
                if (
                    protection.get("type") == "edit"
                    and protection.get("level") in {"sysop", "interface"}
                ):
                    return result("skip", "page_protection")

        # Harmful-content escalation: never launder a threat into an ordinary
        # revert.  A human (and, for oversightable material, an oversighter)
        # should see it.
        if "threat" in rule_flags:
            return result("alert", "threat_content", "human_review_required")

        if lta.matched:
            reasons.append("lta:" + ",".join(lta.rule_ids))

        if diff.changed_chars > policy.max_edit_bytes:
            if score >= review:
                return result("review", "diff_too_large")
            return result("skip", "diff_too_large_low_score")

        if not self.thresholds.ready and not policy.allow_unready_model:
            if score >= review:
                return result("review", "model_not_ready")
            return result("skip", "model_not_ready_low_score")

        if score < review:
            return result("skip", "below_review_threshold")
        if score < auto:
            return result("review", "below_auto_threshold")

        # A known LTA pattern raises the bar rather than lowering it: names and
        # summaries are easy to copy, and a false positive against a new editor
        # is worse than a delayed true positive.
        if lta.matched and score < auto + policy.lta_score_margin:
            return result("review", "lta_score_margin")

        if (
            policy.edit_count_filter
            and edit.user_edit_count is not None
            and edit.user_edit_count > policy.edit_count_threshold
        ):
            warnings = (
                self.store.count_warnings(edit.user, policy.warning_ratio_window_seconds)
                if self.store is not None
                else 0
            )
            if warnings / max(1, edit.user_edit_count) < policy.warning_ratio_threshold:
                return result("review", "edit_count_filter")

        if policy.trial_mode:
            if not (policy.canary_pages or policy.canary_users):
                return result("review", "trial_mode_no_canary")
            if not self.is_canary(edit):
                return result("review", "trial_mode_not_canary")

        rate_reason = self._rate_limit_reason()
        if rate_reason:
            return result("review", rate_reason)
        if self.store is not None:
            now = time.time()
            last_user = self.store.last_action_for_user(edit.user)
            if last_user is not None and now - last_user < policy.per_user_cooldown_seconds:
                return result("review", "user_cooldown")
            last_page = self.store.last_action_for_title(edit.title)
            if last_page is not None and now - last_page < policy.per_page_cooldown_seconds:
                return result("review", "page_cooldown")
            if (
                self.store.count_reverts_for_user_title(edit.user, edit.title)
                >= policy.max_reverts_per_user_page
            ):
                return result("review", "user_page_revert_limit")

        if policy.dry_run:
            return result("revert", "dry_run")
        return result("revert")
