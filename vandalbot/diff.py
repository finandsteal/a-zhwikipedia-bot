"""Diff extraction tuned for MediaWiki revisions.

We deliberately do not need a full Wikitext parser: the model only needs the
inserted and removed character spans, plus a few structural signals.  A
prefix/suffix trim followed by a line diff keeps CPU cost low even for large
articles.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

_REF_RE = re.compile(r"<ref\b[^>]*>.*?</ref\s*>", re.I | re.S)
_REF_SELF_RE = re.compile(r"<ref\b[^>]*/\s*>", re.I)
_TAG_RE = re.compile(r"<[^>]{1,200}>")
_TEMPLATE_RE = re.compile(r"\{\{[^{}]{0,500}\}\}")
_LINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
_EXT_LINK_RE = re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]")
_QUOTE_RE = re.compile(r"'{2,5}")
_WS_RE = re.compile(r"[ \t\u00a0]+")


@dataclass(frozen=True)
class DiffText:
    added: str
    removed: str
    added_chars: int
    removed_chars: int
    added_lines: int
    removed_lines: int
    old_chars: int
    new_chars: int

    @property
    def changed_chars(self) -> int:
        return self.added_chars + self.removed_chars

    @property
    def blanking(self) -> bool:
        removed_visible = len(self.removed.strip())
        added_visible = len(self.added.strip())
        return removed_visible >= 120 and added_visible <= max(20, removed_visible // 20)


def _trim_common(old: str, new: str) -> tuple[str, str]:
    """Strip the common prefix and suffix, returning the changed middles."""
    prefix = os.path.commonprefix([old, new])
    if prefix:
        old, new = old[len(prefix):], new[len(prefix):]
    # Reverse strings to reuse commonprefix for the suffix.
    suffix = os.path.commonprefix([old[::-1], new[::-1]])
    if suffix:
        old, new = old[:-len(suffix)], new[:-len(suffix)]
    return old, new


def _refine_replace(old: str, new: str) -> tuple[list[str], list[str]]:
    """Character-level diff of a replaced block."""
    added: list[str] = []
    removed: list[str] = []
    matcher = SequenceMatcher(None, old, new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete") and i2 > i1:
            removed.append(old[i1:i2])
        if tag in ("replace", "insert") and j2 > j1:
            added.append(new[j1:j2])
    return added, removed


def truncate_middle(text: str, limit: int) -> str:
    """Keep the start and end of a long span (vandalism often bookends)."""
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head - 1
    return text[:head] + "\u2026" + text[-tail:] if tail > 0 else text[:head]


def extract_diff(old: str, new: str, max_chars: int = 900) -> DiffText:
    """Return inserted/removed spans between two revision texts."""
    old = old or ""
    new = new or ""
    if old == new:
        return DiffText("", "", 0, 0, 0, 0, len(old), len(new))

    old_mid, new_mid = _trim_common(old, new)
    old_lines = old_mid.splitlines()
    new_lines = new_mid.splitlines()

    added: list[str] = []
    removed: list[str] = []

    # Avoid pathological quadratic behaviour on very large replacements.
    if len(old_lines) + len(new_lines) > 4000:
        if old_mid:
            removed.append(old_mid)
        if new_mid:
            added.append(new_mid)
    else:
        matcher = SequenceMatcher(None, old_lines, new_lines, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            old_block = "\n".join(old_lines[i1:i2])
            new_block = "\n".join(new_lines[j1:j2])
            if tag == "replace" and len(old_block) + len(new_block) <= 8000:
                a, r = _refine_replace(old_block, new_block)
                added.extend(a)
                removed.extend(r)
            else:
                if old_block:
                    removed.append(old_block)
                if new_block:
                    added.append(new_block)

    added_text = "\n".join(part for part in added if part)
    removed_text = "\n".join(part for part in removed if part)
    return DiffText(
        added=truncate_middle(added_text, max_chars),
        removed=truncate_middle(removed_text, max_chars),
        added_chars=len(added_text),
        removed_chars=len(removed_text),
        added_lines=sum(max(1, part.count("\n") + 1) for part in added if part),
        removed_lines=sum(max(1, part.count("\n") + 1) for part in removed if part),
        old_chars=len(old),
        new_chars=len(new),
    )


def strip_wiki_markup(text: str, limit: int = 300) -> str:
    """Best-effort plain-text rendering for logs and review queues."""
    text = _REF_RE.sub(" ", text)
    text = _REF_SELF_RE.sub(" ", text)
    text = _LINK_RE.sub(lambda m: m.group(2) or m.group(1), text)
    text = _EXT_LINK_RE.sub(lambda m: m.group(1) or "", text)
    text = _TEMPLATE_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    text = _QUOTE_RE.sub("", text)
    text = _WS_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:limit]


def one_line(text: str, limit: int = 160) -> str:
    flat = re.sub(r"\s+", " ", text or "").strip()
    return flat[:limit] + ("…" if len(flat) > limit else "")
