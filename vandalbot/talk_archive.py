"""Monthly archiver for configured user talk pages."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from .config import Config
from .errors import BotError
from .wiki import MediaWikiClient, bots_template_excluded

LOG = logging.getLogger("vandalbot")

_TOP_SECTION_RE = re.compile(r"(?m)^==[^=\n]+==\s*$")
_DATE_PATTERNS = (
    re.compile(r"(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日[^\n]{0,80}?UTC"),
    re.compile(r"(\d{4})-(\d{2})-(\d{2})T\d{2}:\d{2}:\d{2}Z"),
)


def split_top_sections(text: str) -> tuple[str, list[str]]:
    matches = list(_TOP_SECTION_RE.finditer(text))
    if not matches:
        return text, []
    preamble = text[: matches[0].start()]
    sections: list[str] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections.append(text[match.start() : end])
    return preamble, sections


def section_month(section: str) -> tuple[int, int] | None:
    """Return the latest signature month found in a section."""
    dates: list[datetime] = []
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(section):
            try:
                dates.append(
                    datetime(
                        int(match.group(1)),
                        int(match.group(2)),
                        int(match.group(3)),
                    )
                )
            except ValueError:
                continue
    if not dates:
        return None
    latest = max(dates)
    return latest.year, latest.month


def join_sections(preamble: str, sections: list[str]) -> str:
    parts: list[str] = []
    if preamble.strip():
        parts.append(preamble.rstrip())
    parts.extend(section.strip() for section in sections if section.strip())
    return ("\n\n".join(parts) + "\n") if parts else ""


class TalkArchiver:
    def __init__(self, config: Config, client: MediaWikiClient, bot_name: str):
        self.config = config
        self.client = client
        self.bot_name = bot_name

    def archive_users(self, now: datetime | None = None) -> int:
        now = now or datetime.now(timezone.utc)
        total = 0
        for user in self.config.talk_archive.users:
            try:
                total += self.archive_user(user, now)
            except BotError as exc:
                LOG.warning("talk archive failed for %s: %s", user, exc)
        return total

    def archive_user(self, user: str, now: datetime) -> int:
        settings = self.config.talk_archive
        if (
            not settings.enabled
            or self.config.policy.dry_run
            or not self.client.allow_writes
        ):
            return 0
        source_title = f"User talk:{user}"
        source = self.client.get_page(source_title)
        if not source or source.get("content") is None:
            return 0
        content = str(source["content"])
        if bots_template_excluded(content, self.bot_name):
            return 0
        if any(
            protection.get("type") == "edit"
            and protection.get("level") in {"sysop", "interface"}
            for protection in source.get("protection", []) or []
        ):
            return 0

        preamble, sections = split_top_sections(content)
        current_month = (now.year, now.month)
        groups: dict[tuple[int, int], list[int]] = {}
        for index, section in enumerate(sections):
            month = section_month(section)
            if month is not None and month < current_month:
                groups.setdefault(month, []).append(index)
        if not groups:
            return 0

        archived_indices: set[int] = set()
        target_titles: list[str] = []
        for (year, month), indices in sorted(groups.items()):
            pattern = (getattr(settings, "patterns", {}) or {}).get(
                user, settings.archive_pattern
            )
            target_title = pattern.format(
                user=user, year=year, month=month
            )
            target_sections = [sections[index] for index in indices]
            if self._append_to_archive(target_title, target_sections):
                archived_indices.update(indices)
                target_titles.append(target_title)
        if not archived_indices:
            return 0

        remaining = [
            section
            for index, section in enumerate(sections)
            if index not in archived_indices
        ]
        new_source = join_sections(preamble, remaining)
        summary = "存檔：" + "、".join(f"[[{title}]]" for title in target_titles)
        try:
            result = self.client.edit(
                title=source_title,
                text=new_source,
                summary=summary,
                baserevid=int(source.get("lastrevid", 0) or 0) or None,
                bot=True,
            )
            LOG.info("talk archive source edit %s -> %s", source_title, result)
        except BotError as exc:
            LOG.warning("talk archive source edit failed for %s: %s", user, exc)
            return 0
        return len(archived_indices)

    def _append_to_archive(self, title: str, sections: list[str]) -> bool:
        try:
            page = self.client.get_page(title)
        except BotError as exc:
            LOG.warning("talk archive target read failed for %s: %s", title, exc)
            return False
        existing = str(page.get("content") or "") if page else ""
        if existing and bots_template_excluded(existing, self.bot_name):
            return False
        missing = [section.strip() for section in sections if section.strip()]
        pending = [section for section in missing if section not in existing]
        if not pending:
            return True
        addition = "\n\n".join(pending)
        new_content = (
            (existing.rstrip() + "\n\n" + addition + "\n")
            if existing.strip()
            else addition + "\n"
        )
        summary = "存檔：移入舊討論"
        try:
            result = self.client.edit(
                title=title,
                text=new_content,
                summary=summary,
                baserevid=int(page.get("lastrevid", 0) or 0) if page else None,
                bot=True,
            )
            LOG.info("talk archive target edit %s -> %s", title, result)
        except BotError as exc:
            LOG.warning("talk archive target edit failed for %s: %s", title, exc)
            return False
        return True
