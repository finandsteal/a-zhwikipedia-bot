"""Configuration loading and validation.

Configuration lives in a single TOML file.  Secrets are *never* stored in it:
they are read from environment variables named in the ``[auth]`` section.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field, field
from pathlib import Path
from typing import Any

from .errors import ConfigError


@dataclass(frozen=True)
class WikiConfig:
    api_url: str = "https://zh.wikipedia.org/w/api.php"
    user_agent: str = (
        "BSROrMaybeBot/0.1 (https://zh.wikipedia.org/wiki/User:BSROrMaybeBot; "
        "contact: https://zh.wikipedia.org/wiki/User_talk:BSROrMaybeBot) python-requests"
    )
    maxlag: int = 5
    timeout: float = 30.0
    min_interval: float = 0.6
    retries: int = 4


@dataclass(frozen=True)
class AuthConfig:
    # none | oauth2 | botpassword
    mode: str = "none"
    username_env: str = "ZWVB_BOT_USER"
    password_env: str = "ZWVB_BOT_PASS"
    token_env: str = "ZWVB_OAUTH_TOKEN"


@dataclass(frozen=True)
class ModelConfig:
    # dan | ensemble | gbdt | transformer
    kind: str = "dan"  # dan | ensemble | gbdt | transformer
    gbdt_dir: str = "artifacts_gbdt"
    transformer_dir: str = "artifacts_transformer"
    ensemble_dir: str = "artifacts_ensemble"
    path: str = "artifacts/model.npz"
    vocab_path: str = "artifacts/vocab.json"
    meta_path: str = "artifacts/feature_meta.json"
    thresholds_path: str = "artifacts/thresholds.json"


@dataclass(frozen=True)
class AbTestConfig:
    """Live paired A/B scoring and candidate-upgrade observation."""

    enabled: bool = False
    label: str = "old"
    kind: str = "dan"
    ensemble_dir: str = "artifacts/ensemble_previous"
    path: str = "artifacts/model.npz"
    vocab_path: str = "artifacts/vocab.json"
    meta_path: str = "artifacts/feature_meta.json"
    thresholds_path: str = "artifacts/thresholds.json"
    auto_threshold: float | None = None
    log_file: str = "reports/ab_shadow.jsonl"
    candidate_dir: str = "artifacts/.ensemble_candidate"
    candidate_min_observation_days: float = 7.0
    candidate_max_observation_days: float = 60.0
    candidate_min_label_age_days: float = 2.0
    candidate_min_rows: int = 100
    candidate_min_positives: int = 10
    candidate_min_improvement: float = 0.001
    candidate_auc_tolerance: float = 0.002

    def as_model_config(self) -> ModelConfig:
        return ModelConfig(
            kind=self.kind,
            ensemble_dir=self.ensemble_dir,
            path=self.path,
            vocab_path=self.vocab_path,
            meta_path=self.meta_path,
            thresholds_path=self.thresholds_path,
        )


@dataclass(frozen=True)
class PolicyConfig:
    enabled: bool = True
    # dry_run=True performs every read and score, but no write.
    dry_run: bool = True
    # trial_mode restricts writes to canary pages/users.
    trial_mode: bool = True
    namespaces: list[int] = field(default_factory=lambda: [0])

    # None means "use artifacts/thresholds.json".
    auto_threshold: float | None = None
    review_threshold: float = 0.5
    target_precision: float = 0.99
    min_recall: float = 0.10
    allow_unready_model: bool = False

    min_edit_bytes: int = 5
    max_edit_bytes: int = 50_000
    max_reverts_per_minute: int = 4
    max_reverts_per_hour: int = 40
    max_reverts_per_day: int = 200
    # Never revert the same user more than this many times on the same page.
    max_reverts_per_user_page: int = 1
    per_user_cooldown_seconds: int = 900
    per_page_cooldown_seconds: int = 900
    max_consecutive_errors: int = 3

    # ClueBot NG-style post-processing filter: established editors with a low
    # warning ratio are reviewed instead of auto-reverted.
    edit_count_filter: bool = True
    edit_count_threshold: int = 50
    warning_ratio_threshold: float = 0.10
    warning_ratio_window_seconds: int = 30 * 86_400

    warn: bool = False
    # none | plain | template
    warn_mode: str = "none"
    warn_template: str = "{{subst:uw-vandalism1|%s}}"
    # Optional escalation ladder; if non-empty, level N is chosen from the
    # user's warning count in the last 30 days.
    warn_templates: list[str] = field(default_factory=list)
    warn_cooldown_seconds: int = 86_400

    # ClueBot NG-style summary template.  Placeholders: bot, user, title,
    # revid, score.
    # rollback uses action=rollback (requires the rollback right);
    # undo uses a normal edit with baserevid.  Rollback is the default.
    revert_method: str = "rollback"
    rollback_allow_multi: bool = False
    revert_summary: str = (
        "回退疑似破壞性編輯（模型分數 {score:.3f}）；"
        "如為誤判請回退並通知 [[User:{bot}]]。"
    )
    # ClueBot NG-style on-wiki emergency shutoff page.  Empty disables.
    # The page is treated as "off" when its trimmed content is False/0/no/off.
    run_page: str = ""

    # Optional on-wiki log page (requires approval); empty disables.
    report_page: str = ""
    # Shadow mode: append suspicious edits to the bot's own User: subpage.
    sus_page: str = "User:BSROrMaybeBot/sus"
    sus_page_enabled: bool = False
    sus_page_min_interval: float = 5.0
    # Optional generic JSON webhook (Discord/Slack compatible payload).
    webhook_url: str = ""

    whitelist_pages: list[str] = field(default_factory=list)
    whitelist_users: list[str] = field(default_factory=list)
    # Never revert users in these MediaWiki groups.  "bot" also covers
    # unflagged bots once groups are fetched; "extendedconfirmed" is the
    # requested trusted-editor whitelist.
    trusted_groups: list[str] = field(
        default_factory=lambda: [
            "bot", "autoconfirmed", "extendedconfirmed", "autoreviewer",
            "patroller", "rollbacker", "sysop",
        ]
    )
    canary_pages: list[str] = field(default_factory=list)
    canary_users: list[str] = field(default_factory=list)

    # Edits carrying these tags are counter-vandalism actions, not candidates.
    ignore_tags: list[str] = field(
        default_factory=lambda: [
            "mw-undo",
            "mw-rollback",
            "mw-manual-revert",
            "mw-reverted",
        ]
    )
    # If the summary matches this, the edit is a revert, not a candidate.
    revert_comment_regex: str = (
        r"(?i)(回退|撤銷|撤销|还原|還原|rv\b|revert|rollback|undid|undo)"
    )

    # Minimum model score margin for LTA-matched edits.  LTA is never a
    # sufficient reason to revert on its own.
    lta_score_margin: float = 0.02


@dataclass(frozen=True)
class CascadeConfig:
    enabled: bool = True
    skip_format: bool = True
    skip_redirect: bool = True


@dataclass(frozen=True)
class LtaConfig:
    enabled: bool = True
    rules_path: str = "config/lta_rules.toml"


@dataclass(frozen=True)
class ReportConfig:
    dir: str = "reports"
    audit_jsonl: str = "reports/audit.jsonl"
    db_path: str = "data/state.sqlite3"
    dashboard_md: str = "reports/dashboard.md"


@dataclass(frozen=True)
class FeedConfig:
    # poll: wait for poll_seconds; eventstream: use EventStreams as a wakeup
    mode: str = "poll"
    eventstream_url: str = "https://stream.wikimedia.org/v2/stream/recentchange"
    reconnect_seconds: float = 5.0
    wakeup_min_interval_seconds: float = 2.0


@dataclass(frozen=True)
class TalkArchiveConfig:
    enabled: bool = False
    users: list[str] = field(default_factory=list)
    archive_pattern: str = "User talk:{user}/存檔/{year}/{month}月"
    patterns: dict[str, str] = field(default_factory=dict)
    interval_seconds: int = 21_600


@dataclass(frozen=True)
class FeedbackConfig:
    enabled: bool = False
    talk_page: str = "User talk:BSROrMaybeBot"
    # The template pages currently contain 「誤報確定」 (yes) and 「並非誤報」 (no).
    yes_template: str = "User:BSROrMaybeBot/template:yes"
    no_template: str = "User:BSROrMaybeBot/template:no"
    yes_label: str = "good"
    no_label: str = "bad"
    allowed_groups: list[str] = field(
        default_factory=lambda: ["extendedconfirmed", "sysop"]
    )
    label_weight: float = 5.0
    max_history_revisions: int = 500
    include_archives: bool = True
    labels_file: str = "data/feedback_labels.jsonl"
    archive_dir: str = "data/feedback"
    rejected_archive_dir: str = "data/feedback_rejected"
    retrain_train_dataset: str = "data/splits_ctx_big/train.jsonl"
    retrain_val_dataset: str = "data/splits_ctx_big/val_prod.jsonl"
    retrain_test_dataset: str = "data/splits_ctx_big/test_prod.jsonl"
    retrain_dataset: str = "data/dataset_retrain.jsonl"
    staging_dir: str = "artifacts/.ensemble_staging"
    target_precision: float = 0.995
    min_recall: float = 0.005
    preserve_auto_threshold: bool = True
    min_feedback_labels: int = 1
    month_min_improvement: float = 0.0005
    min_improvement: float = 0.001
    promotion_tolerance: float = 0.002
    auto_undo: bool = False
    auto_undo_interval_seconds: int = 300
    auto_live_enabled: bool = True
    auto_live_days: int = 45
    auto_live_min_age_days: float = 2.0
    auto_live_max_positives: int = 500
    auto_live_max_negatives: int = 2000
    auto_live_negative_ratio: float = 4.0
    auto_live_weight: float = 1.0


@dataclass(frozen=True)
class Config:
    wiki: WikiConfig
    auth: AuthConfig
    model: ModelConfig
    policy: PolicyConfig
    lta: LtaConfig
    report: ReportConfig
    source_path: Path
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    feed: FeedConfig = field(default_factory=FeedConfig)
    talk_archive: TalkArchiveConfig = field(default_factory=TalkArchiveConfig)
    ab_test: AbTestConfig = field(default_factory=AbTestConfig)

    def validate(self) -> None:
        if self.wiki.maxlag < 0:
            raise ConfigError("wiki.maxlag must be >= 0")
        if self.wiki.min_interval < 0:
            raise ConfigError("wiki.min_interval must be >= 0")
        if not self.wiki.api_url.startswith("https://"):
            raise ConfigError("wiki.api_url must use https")
        if self.auth.mode not in {"none", "oauth2", "botpassword"}:
            raise ConfigError("auth.mode must be none, oauth2, or botpassword")
        if self.model.kind not in {"dan", "ensemble", "gbdt", "transformer"}:
            raise ConfigError(
                "model.kind must be dan, ensemble, gbdt, or transformer"
            )
        if self.auth.mode != "none" and self.policy.dry_run is False:
            pass  # credentials are checked at client construction
        for name in ("auto_threshold",):
            value = getattr(self.policy, name)
            if value is not None and not 0.0 <= value <= 1.0:
                raise ConfigError(f"policy.{name} must be between 0 and 1")
        if not 0.0 < self.policy.review_threshold < 1.0:
            raise ConfigError("policy.review_threshold must be in (0, 1)")
        if not 0.0 < self.policy.target_precision <= 1.0:
            raise ConfigError("policy.target_precision must be in (0, 1]")
        if not 0.0 <= self.policy.min_recall <= 1.0:
            raise ConfigError("policy.min_recall must be in [0, 1]")
        if not self.policy.namespaces:
            raise ConfigError("policy.namespaces must not be empty")
        if any(ns < 0 for ns in self.policy.namespaces):
            raise ConfigError("policy.namespaces must be non-negative")
        if self.policy.max_edit_bytes <= self.policy.min_edit_bytes:
            raise ConfigError("policy.max_edit_bytes must exceed min_edit_bytes")
        if self.policy.warn_mode not in {"none", "plain", "template"}:
            raise ConfigError("policy.warn_mode must be none, plain, or template")
        for key, value in (
            ("max_reverts_per_minute", self.policy.max_reverts_per_minute),
            ("max_reverts_per_hour", self.policy.max_reverts_per_hour),
            ("max_reverts_per_day", self.policy.max_reverts_per_day),
            ("max_reverts_per_user_page", self.policy.max_reverts_per_user_page),
            ("max_consecutive_errors", self.policy.max_consecutive_errors),
        ):
            if value < 1:
                raise ConfigError(f"policy.{key} must be >= 1")
        if not self.policy.allow_unready_model and self.policy.auto_threshold is not None:
            raise ConfigError(
                "policy.auto_threshold is set while allow_unready_model is false; "
                "set allow_unready_model=true only for a supervised experiment"
            )
        if self.policy.edit_count_threshold < 0:
            raise ConfigError("policy.edit_count_threshold must be >= 0")
        if not 0.0 <= self.policy.warning_ratio_threshold <= 1.0:
            raise ConfigError("policy.warning_ratio_threshold must be between 0 and 1")
        if self.policy.warning_ratio_window_seconds < 0:
            raise ConfigError("policy.warning_ratio_window_seconds must be >= 0")
        if self.feed.mode not in {"poll", "eventstream"}:
            raise ConfigError("feed.mode must be poll or eventstream")
        if not self.feed.eventstream_url.startswith("https://"):
            raise ConfigError("feed.eventstream_url must use https")
        if self.feed.reconnect_seconds <= 0:
            raise ConfigError("feed.reconnect_seconds must be > 0")
        if self.feed.wakeup_min_interval_seconds < 0:
            raise ConfigError("feed.wakeup_min_interval_seconds must be >= 0")
        if self.talk_archive.enabled and not self.talk_archive.users:
            raise ConfigError("talk_archive.users must not be empty when enabled")
        if self.talk_archive.interval_seconds < 1:
            raise ConfigError("talk_archive.interval_seconds must be >= 1")
        for placeholder in ("{user}", "{year}", "{month}"):
            if placeholder not in self.talk_archive.archive_pattern:
                raise ConfigError(
                    f"talk_archive.archive_pattern must contain {placeholder}"
                )
        for user, pattern in self.talk_archive.patterns.items():
            for placeholder in ("{user}", "{year}", "{month}"):
                if placeholder not in pattern:
                    raise ConfigError(
                        f"talk_archive.patterns[{user}] must contain {placeholder}"
                    )
        if self.feedback.yes_label not in {"bad", "good"}:
            raise ConfigError("feedback.yes_label must be bad or good")
        if self.feedback.no_label not in {"bad", "good"}:
            raise ConfigError("feedback.no_label must be bad or good")
        if not self.feedback.allowed_groups:
            raise ConfigError("feedback.allowed_groups must not be empty")
        if self.feedback.label_weight <= 0:
            raise ConfigError("feedback.label_weight must be > 0")
        if self.feedback.max_history_revisions < 1:
            raise ConfigError("feedback.max_history_revisions must be >= 1")
        if not 0.0 < self.feedback.target_precision <= 1.0:
            raise ConfigError("feedback.target_precision must be in (0, 1]")
        if not 0.0 <= self.feedback.min_recall <= 1.0:
            raise ConfigError("feedback.min_recall must be in [0, 1]")
        if self.feedback.min_feedback_labels < 0:
            raise ConfigError("feedback.min_feedback_labels must be >= 0")
        if self.feedback.month_min_improvement < 0:
            raise ConfigError("feedback.month_min_improvement must be >= 0")
        if self.feedback.min_improvement < 0:
            raise ConfigError("feedback.min_improvement must be >= 0")
        if self.feedback.promotion_tolerance < 0:
            raise ConfigError("feedback.promotion_tolerance must be >= 0")
        if self.feedback.auto_undo_interval_seconds < 1:
            raise ConfigError("feedback.auto_undo_interval_seconds must be >= 1")
        if self.feedback.auto_live_days < 1:
            raise ConfigError("feedback.auto_live_days must be >= 1")
        if self.feedback.auto_live_min_age_days < 0:
            raise ConfigError("feedback.auto_live_min_age_days must be >= 0")
        if self.feedback.auto_live_max_positives < 0:
            raise ConfigError("feedback.auto_live_max_positives must be >= 0")
        if self.feedback.auto_live_max_negatives < 0:
            raise ConfigError("feedback.auto_live_max_negatives must be >= 0")
        if self.feedback.auto_live_negative_ratio < 0:
            raise ConfigError("feedback.auto_live_negative_ratio must be >= 0")
        if self.feedback.auto_live_weight <= 0:
            raise ConfigError("feedback.auto_live_weight must be > 0")
        if self.ab_test.kind not in {"dan", "ensemble"}:
            raise ConfigError("ab_test.kind must be dan or ensemble")
        if not self.ab_test.label.strip():
            raise ConfigError("ab_test.label must not be empty")
        if self.ab_test.auto_threshold is not None and not (
            0.0 <= self.ab_test.auto_threshold <= 1.0
        ):
            raise ConfigError("ab_test.auto_threshold must be between 0 and 1")
        if self.ab_test.enabled and not self.ab_test.log_file.strip():
            raise ConfigError("ab_test.log_file must not be empty when enabled")
        if not self.ab_test.candidate_dir.strip():
            raise ConfigError("ab_test.candidate_dir must not be empty")
        if self.ab_test.candidate_min_observation_days < 0:
            raise ConfigError("ab_test.candidate_min_observation_days must be >= 0")
        if (
            self.ab_test.candidate_max_observation_days
            < self.ab_test.candidate_min_observation_days
        ):
            raise ConfigError(
                "ab_test.candidate_max_observation_days must be >= "
                "candidate_min_observation_days"
            )
        if self.ab_test.candidate_min_label_age_days < 0:
            raise ConfigError("ab_test.candidate_min_label_age_days must be >= 0")
        if self.ab_test.candidate_min_rows < 1:
            raise ConfigError("ab_test.candidate_min_rows must be >= 1")
        if self.ab_test.candidate_min_positives < 1:
            raise ConfigError("ab_test.candidate_min_positives must be >= 1")
        if self.ab_test.candidate_min_improvement < 0:
            raise ConfigError("ab_test.candidate_min_improvement must be >= 0")
        if self.ab_test.candidate_auc_tolerance < 0:
            raise ConfigError("ab_test.candidate_auc_tolerance must be >= 0")

    @property
    def project_root(self) -> Path:
        """Best-effort project root (the parent of the config directory)."""
        parent = self.source_path.resolve().parent
        return parent.parent if parent.name == "config" else parent

    def resolve(self, relative: str) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else self.project_root / path

    def secret(self, env_name: str) -> str | None:
        value = os.environ.get(env_name)
        return value if value else None


_SECTIONS: dict[str, type] = {
    "wiki": WikiConfig,
    "auth": AuthConfig,
    "model": ModelConfig,
    "policy": PolicyConfig,
    "cascade": CascadeConfig,
    "lta": LtaConfig,
    "report": ReportConfig,
    "feedback": FeedbackConfig,
    "feed": FeedConfig,
    "talk_archive": TalkArchiveConfig,
    "ab_test": AbTestConfig,
}


def _build_section(cls: type, data: dict[str, Any], section: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"[{section}] must be a table")
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(
            f"unknown key(s) in [{section}]: {', '.join(sorted(unknown))}"
        )
    try:
        return cls(**data)
    except TypeError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"invalid [{section}]: {exc}") from exc


def load_config(path: str | Path = "config/config.toml") -> Config:
    source = Path(path)
    if not source.is_file():
        raise ConfigError(f"config file not found: {source}")
    try:
        raw = tomllib.loads(source.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {source}: {exc}") from exc

    unknown_sections = set(raw) - set(_SECTIONS)
    if unknown_sections:
        raise ConfigError(
            "unknown section(s): " + ", ".join(sorted(unknown_sections))
        )

    sections = {}
    for name, cls in _SECTIONS.items():
        sections[name] = _build_section(cls, raw.get(name, {}), name)

    cfg = Config(source_path=source, **sections)
    cfg.validate()
    return cfg


def default_config_path() -> str:
    return os.environ.get("ZWVB_CONFIG", "config/config.toml")
