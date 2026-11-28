"""Cheap, deterministic pre-model filters.

Stage 0 of the cascade: skip edits that cannot be vandalism by construction
(formatting, whitespace, traditional/simplified conversion, redirects).
"""

from __future__ import annotations

import re

from opencc import OpenCC

from .sections import is_redirect
from .types import Edit

_T2S = OpenCC("t2s")
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_PUNCT = re.compile(r"[\s，。、；：！？…—\-–—（）()\[\]【】「」『』《》〈〉“”‘’·,.;:!?\"'|]+")
_TEMPLATE_SPACE = re.compile(r"(\{\{|\}\}|\|)\s+")


def visible_key(text: str) -> str:
    """Normalize text for 'did the rendered content actually change?' checks."""
    text = _COMMENT.sub("", text or "")
    text = _T2S.convert(text)
    text = _TEMPLATE_SPACE.sub(r"\1", text)
    return _PUNCT.sub("", text)


def format_or_script_only(old_text: str, new_text: str) -> bool:
    if not old_text or not new_text:
        return False
    if old_text == new_text:
        return False
    return visible_key(old_text) == visible_key(new_text)


class Cascade:
    def __init__(self, enabled: bool = True, skip_format: bool = True, skip_redirect: bool = True):
        self.enabled = enabled
        self.skip_format = skip_format
        self.skip_redirect = skip_redirect

    def check(self, edit: Edit, old_text: str, new_text: str) -> str | None:
        if not self.enabled:
            return None
        if self.skip_redirect and new_text and is_redirect(new_text) and not is_redirect(old_text):
            return "cascade_redirect"
        if self.skip_format and format_or_script_only(old_text, new_text):
            return "cascade_format_or_script_only"
        return None
