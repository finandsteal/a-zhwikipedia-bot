"""Section-aware change records for the GBDT model.

MediaWiki articles are edited section by section.  Truncating the whole diff to
900 characters (as the neural model does) loses which sections changed and how
much of each section was removed.  This module keeps a complete record per
changed section: heading, level, character counts, blanking, and structural
changes (refs/categories/templates/links/tables), plus aggregate features.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Iterable

from .diff import DiffText, extract_diff
from .types import Edit

_HEADING_RE = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")
_REF_RE = re.compile(r"<ref\b|\{\{\s*(?:cite|citation|sfn|harvnb)", re.I)
_CAT_RE = re.compile(r"\[\[\s*(?:Category|分類|分类)\s*:", re.I)
_TEMPLATE_RE = re.compile(r"\{\{")
_LINK_RE = re.compile(r"\[\[")
_TABLE_RE = re.compile(r"\{\|")
_REDIRECT_RE = re.compile(r"^\s*#\s*(redirect|重定向)", re.I)
_SUMMARY_REVERT = re.compile(r"(?i)(回退|撤銷|撤销|还原|還原|rv\b|revert|rollback|undo|undid)")
_SUMMARY_POLICY = re.compile(r"(?i)(WP:|Wikipedia:|方針|方针|指引|CSD|G\d{1,2}|COPYVIO|侵權|侵权|存廢|存废|AFD|RFD)")
_SUMMARY_SPEEDY = re.compile(r"(?i)(CSD|G\d{1,2}|快速刪除|快速删除|db-)")
_SUMMARY_COPYVIO = re.compile(r"(?i)(copyvio|侵權|侵权|版權|版权)")
_SUMMARY_REDIRECT = re.compile(r"(?i)(重定向|redirect|R\d|RFD)")
_SUMMARY_BLANK = re.compile(r"(?i)(清空|空白|blank|移除|remove)")


@dataclass(frozen=True)
class Section:
    heading: str
    level: int
    body: str


@dataclass(frozen=True)
class SectionChange:
    heading: str
    level: int
    old_chars: int
    new_chars: int
    added_chars: int
    removed_chars: int
    added_lines: int
    removed_lines: int
    blanked: bool
    refs_added: int
    refs_removed: int
    categories_added: int
    categories_removed: int
    templates_added: int
    templates_removed: int
    links_added: int
    links_removed: int
    tables_added: int
    tables_removed: int
    added_sample: str
    removed_sample: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SectionFeatures:
    values: dict[str, float]
    changed_titles: tuple[str, ...]


def split_sections(text: str) -> list[Section]:
    text = text or ""
    lines = text.splitlines(keepends=True)
    sections: list[Section] = []
    heading = ""
    level = 0
    body: list[str] = []
    for line in lines:
        match = _HEADING_RE.match(line.rstrip("\n"))
        if match:
            sections.append(Section(heading=heading, level=level, body="".join(body)))
            heading = match.group(2).strip()
            level = len(match.group(1))
            body = []
        else:
            body.append(line)
    sections.append(Section(heading=heading, level=level, body="".join(body)))
    return sections


def _key(section: Section, occurrence: dict[str, int]) -> tuple[str, int]:
    h = section.heading.casefold().strip()
    n = occurrence.get(h, 0)
    occurrence[h] = n + 1
    return h, n


def _count(pattern: re.Pattern[str], text: str) -> int:
    return len(pattern.findall(text)) if text else 0


def _change_for(old: Section, new: Section, diff: DiffText) -> SectionChange:
    added, removed = diff.added, diff.removed
    return SectionChange(
        heading=new.heading or old.heading,
        level=new.level or old.level,
        old_chars=len(old.body),
        new_chars=len(new.body),
        added_chars=diff.added_chars,
        removed_chars=diff.removed_chars,
        added_lines=diff.added_lines,
        removed_lines=diff.removed_lines,
        blanked=bool(old.body.strip()) and not new.body.strip(),
        refs_added=_count(_REF_RE, added),
        refs_removed=_count(_REF_RE, removed),
        categories_added=_count(_CAT_RE, added),
        categories_removed=_count(_CAT_RE, removed),
        templates_added=_count(_TEMPLATE_RE, added),
        templates_removed=_count(_TEMPLATE_RE, removed),
        links_added=_count(_LINK_RE, added),
        links_removed=_count(_LINK_RE, removed),
        tables_added=_count(_TABLE_RE, added),
        tables_removed=_count(_TABLE_RE, removed),
        added_sample=added[:1200],
        removed_sample=removed[:1200],
    )


def section_changes(old_text: str, new_text: str) -> tuple[list[SectionChange], SectionFeatures]:
    old_sections = split_sections(old_text)
    new_sections = split_sections(new_text)
    old_occ: dict[str, int] = {}
    new_occ: dict[str, int] = {}
    old_map = {_key(s, old_occ): s for s in old_sections}
    new_map = {_key(s, new_occ): s for s in new_sections}

    changes: list[SectionChange] = []
    for key in sorted(set(old_map) | set(new_map), key=lambda k: (k[0], k[1])):
        old = old_map.get(key)
        new = new_map.get(key)
        if old is None:
            old = Section(heading=new.heading, level=new.level, body="")
        if new is None:
            new = Section(heading=old.heading, level=old.level, body="")
        if old.body == new.body:
            continue
        diff = extract_diff(old.body, new.body, max_chars=2000)
        changes.append(_change_for(old, new, diff))

    values: dict[str, float] = {}
    values["section_count_old"] = float(len(old_sections))
    values["section_count_new"] = float(len(new_sections))
    values["section_changed_count"] = float(len(changes))
    values["section_changed_ratio"] = len(changes) / max(1, len(old_sections))
    values["section_lead_changed"] = float(any(c.heading == "" for c in changes))
    values["section_blanked_count"] = float(sum(c.blanked for c in changes))
    values["section_added_chars"] = float(sum(c.added_chars for c in changes))
    values["section_removed_chars"] = float(sum(c.removed_chars for c in changes))
    values["section_max_added"] = float(max((c.added_chars for c in changes), default=0))
    values["section_max_removed"] = float(max((c.removed_chars for c in changes), default=0))
    values["section_max_removed_ratio"] = float(
        max((c.removed_chars / max(1, c.old_chars) for c in changes), default=0.0)
    )
    values["section_heading_added"] = float(len(set(new_map) - set(old_map)))
    values["section_heading_removed"] = float(len(set(old_map) - set(new_map)))
    values["section_refs_added"] = float(sum(c.refs_added for c in changes))
    values["section_refs_removed"] = float(sum(c.refs_removed for c in changes))
    values["section_categories_added"] = float(sum(c.categories_added for c in changes))
    values["section_categories_removed"] = float(sum(c.categories_removed for c in changes))
    values["section_templates_added"] = float(sum(c.templates_added for c in changes))
    values["section_templates_removed"] = float(sum(c.templates_removed for c in changes))
    values["section_links_added"] = float(sum(c.links_added for c in changes))
    values["section_links_removed"] = float(sum(c.links_removed for c in changes))
    values["section_tables_added"] = float(sum(c.tables_added for c in changes))
    values["section_tables_removed"] = float(sum(c.tables_removed for c in changes))

    titles = tuple(c.heading for c in changes if c.heading)[:30]
    return changes, SectionFeatures(values=values, changed_titles=titles)


def is_redirect(text: str) -> bool:
    return bool(_REDIRECT_RE.match(text or ""))


def is_maintenance_comment(comment: str) -> bool:
    return bool(
        _SUMMARY_REVERT.search(comment or "")
        or _SUMMARY_POLICY.search(comment or "")
        or _SUMMARY_SPEEDY.search(comment or "")
        or _SUMMARY_COPYVIO.search(comment or "")
        or _SUMMARY_REDIRECT.search(comment or "")
        or _SUMMARY_BLANK.search(comment or "")
    )


def maintenance_features(
    edit: Edit, old_text: str, new_text: str, section_values: dict[str, float] | None = None
) -> dict[str, float]:
    """Features that describe normal maintenance, not vandalism."""
    comment = edit.comment or ""
    old_redirect = is_redirect(old_text)
    new_redirect = is_redirect(new_text)
    old_size = max(0, edit.old_size)
    sec_old = float((section_values or {}).get("section_count_old", 1))

    values = {
        "maintenance_summary_revert": float(bool(_SUMMARY_REVERT.search(comment))),
        "maintenance_summary_policy": float(bool(_SUMMARY_POLICY.search(comment))),
        "maintenance_summary_speedy": float(bool(_SUMMARY_SPEEDY.search(comment))),
        "maintenance_summary_copyvio": float(bool(_SUMMARY_COPYVIO.search(comment))),
        "maintenance_summary_redirect": float(bool(_SUMMARY_REDIRECT.search(comment))),
        "maintenance_summary_blank": float(bool(_SUMMARY_BLANK.search(comment))),
        "maintenance_redirect_new": float(new_redirect and not old_redirect),
        "maintenance_redirect_removed": float(old_redirect and not new_redirect),
        "maintenance_redirect_added": float(new_redirect and not old_redirect),
        "maintenance_short_page": float(old_size < 2000 or sec_old <= 1),
        "maintenance_net_negative": float(edit.new_size < edit.old_size),
        "maintenance_net_positive": float(edit.new_size > edit.old_size),
        "maintenance_bytes_per_section": min(
            20.0, abs(edit.new_size - edit.old_size) / max(1.0, sec_old)
        ),
    }
    return values


def feature_names(changes: Iterable[SectionChange] | None = None) -> list[str]:
    # Stable order for the GBDT artifact.
    return [
        "section_count_old",
        "section_count_new",
        "section_changed_count",
        "section_changed_ratio",
        "section_lead_changed",
        "section_blanked_count",
        "section_added_chars",
        "section_removed_chars",
        "section_max_added",
        "section_max_removed",
        "section_max_removed_ratio",
        "section_heading_added",
        "section_heading_removed",
        "section_refs_added",
        "section_refs_removed",
        "section_categories_added",
        "section_categories_removed",
        "section_templates_added",
        "section_templates_removed",
        "section_links_added",
        "section_links_removed",
        "section_tables_added",
        "section_tables_removed",
        "maintenance_summary_revert",
        "maintenance_summary_policy",
        "maintenance_summary_speedy",
        "maintenance_summary_copyvio",
        "maintenance_summary_redirect",
        "maintenance_summary_blank",
        "maintenance_redirect_new",
        "maintenance_redirect_removed",
        "maintenance_redirect_added",
        "maintenance_short_page",
        "maintenance_net_negative",
        "maintenance_net_positive",
        "maintenance_bytes_per_section",
    ]
