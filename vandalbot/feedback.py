"""Parse on-wiki misclassification feedback.

Reports live on a talk page.  Each report section contains a diff link and a
resolved tag such as ``{{User:BSROrMaybeBot/template:yes}}`` (``誤報確定``) or
``{{User:BSROrMaybeBot/template:no}}`` (``並非誤報``).  Short aliases such as
``{{/yes}}`` and ``{{/no}}`` are accepted too.  The parser is
intentionally small and dependency-free so its rules can be unit-tested.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(={1,6})\s*(.+?)\s*\1\s*$", re.M)
_TEMPLATE_RE = re.compile(
    r"\{\{\s*((?:subst:|safesubst:)?[^{}|\n]+?)\s*(?:\||\}\})", re.I
)
_DIFF_SPECIAL_RE = re.compile(r"Special:Diff/(\d+)(?:/(\d+))?", re.I)
_DIFF_PARAM_RE = re.compile(r"(?:[?&]|\b)diff=(\d+)", re.I)
_DIFF_TEMPLATE_RE = re.compile(
    r"\{\{\s*(?:diff|Diff)\s*\|\s*(\d+)(?:\s*\|\s*(\d+))?", re.I
)


@dataclass(frozen=True)
class FeedbackTag:
    revid: int
    kind: str  # "yes" (confirmed misreport) | "no" (not a misreport)
    section: str = ""


def normalise_template_title(raw: str) -> str:
    """Normalize a template invocation title the way comparisons need."""
    title = raw.strip()
    title = re.sub(r"^(?:subst|safesubst)\s*:\s*", "", title, flags=re.I)
    title = title.lstrip(":").strip()
    title = title.replace("_", " ")
    title = re.sub(r"\s+", " ", title)
    return title.casefold()


def _template_aliases(title: str) -> set[str]:
    full = normalise_template_title(title)
    aliases = {full}
    if ":" in full:
        _namespace, rest = full.split(":", 1)
        aliases.add(rest)
        if "/" in rest:
            aliases.add("/" + rest.split("/", 1)[1])
        if ":" in rest:
            aliases.add("/" + rest.rsplit(":", 1)[1])
    return aliases


def _split_top_sections(wikitext: str) -> list[tuple[str, str]]:
    headings = list(_HEADING_RE.finditer(wikitext))
    starts = [m for m in headings if len(m.group(1)) == 2]
    if not starts:
        return [("", wikitext)]
    sections: list[tuple[str, str]] = []
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(wikitext)
        sections.append((match.group(2).strip(), wikitext[match.start():end]))
    return sections


def extract_revision_ids(text: str) -> list[int]:
    ids: list[int] = []
    for match in _DIFF_SPECIAL_RE.finditer(text):
        ids.append(int(match.group(2) or match.group(1)))
    for match in _DIFF_PARAM_RE.finditer(text):
        ids.append(int(match.group(1)))
    for match in _DIFF_TEMPLATE_RE.finditer(text):
        ids.append(int(match.group(2) or match.group(1)))
    return list(dict.fromkeys(ids))


def parse_feedback_tags(
    wikitext: str,
    *,
    yes_template: str,
    no_template: str,
) -> list[FeedbackTag]:
    """Return every (revid, yes/no) tagged report found in ``wikitext``."""
    yes_aliases = _template_aliases(yes_template)
    no_aliases = _template_aliases(no_template)
    tags: list[FeedbackTag] = []

    for section_name, section_text in _split_top_sections(wikitext):
        kinds: set[str] = set()
        for template in _TEMPLATE_RE.findall(section_text):
            title = normalise_template_title(template)
            if title in yes_aliases:
                kinds.add("yes")
            elif title in no_aliases:
                kinds.add("no")
        if not kinds:
            continue
        revids = extract_revision_ids(section_text)
        for revid in revids:
            for kind in sorted(kinds):
                tags.append(FeedbackTag(revid=revid, kind=kind, section=section_name))
    return tags
