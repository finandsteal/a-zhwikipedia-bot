"""Append suspicious edits to the bot's own User: subpage (shadow mode)."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from .errors import SafetyError, WikiError
from .pipeline import ScoredEdit
from .types import Decision
from .wiki import MediaWikiClient

HEADER = """{{ombox|text=這是 [[User:BSROrMaybeBot|BSROrMaybeBot]] 的 shadow/dry-run 可疑編輯清單，只供人手複核；bot 不會從這裡自動回退。}}
"""


class SuspectPage:
    def __init__(self, client: MediaWikiClient, title: str, min_interval: float = 5.0):
        self.client = client
        self.title = title
        self.min_interval = max(0.0, min_interval)
        self._last = 0.0

    def _line(self, scored: ScoredEdit, decision: Decision) -> str:
        e = scored.edit
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        url = (
            f"https://zh.wikipedia.org/w/index.php?diff={e.revid}"
            f"&oldid={e.parentid}"
        )
        reasons = ", ".join(decision.reasons)[:120]
        return (
            f"* {stamp} — [[{e.title}]] — [[User:{e.user}|{e.user}]] — "
            f"score {scored.score:.3f} — {reasons} — [diff]({url})"
        )

    def append(self, scored: ScoredEdit, decision: Decision) -> None:
        now = time.time()
        if now - self._last < self.min_interval:
            return
        self._last = now
        if not self.client.allow_writes:
            raise SafetyError("client is read-only; cannot write sus page")
        page = self.client.get_page(self.title)
        content = (page or {}).get("content") or HEADER
        marker = f"diff={scored.edit.revid}"
        if marker in content:
            return
        content = content.rstrip() + "\n" + self._line(scored, decision) + "\n"
        self.client.edit(
            title=self.title,
            text=content,
            summary=f"記錄可疑編輯 {scored.edit.revid}",
            baserevid=(page or {}).get("lastrevid") or None,
            bot=True,
        )
