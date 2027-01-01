"""Small shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class Edit:
    """A single revision change, normalized from recentchanges or a dataset."""

    revid: int
    parentid: int
    title: str
    user: str
    timestamp: str
    comment: str = ""
    tags: tuple[str, ...] = ()
    old_size: int = 0
    new_size: int = 0
    ns: int = 0
    pageid: int = 0
    is_new: bool = False
    is_minor: bool = False
    is_anon: bool = False
    is_temp: bool = False
    is_bot: bool = False
    # Filled by the live daemon from list=users&usprop=groups.
    groups: tuple[str, ...] = ()
    groups_known: bool = False
    user_edit_count: int | None = None
    source: str = "live"
    label: int | None = None
    weight: float = 1.0

    @property
    def delta(self) -> int:
        return self.new_size - self.old_size

    @property
    def tag_set(self) -> set[str]:
        return {t.lower() for t in self.tags}

    @classmethod
    def from_dict(cls, raw: dict) -> "Edit":
        return cls(
            revid=int(raw["revid"]),
            parentid=int(raw.get("parentid") or raw.get("old_revid") or 0),
            title=str(raw.get("title", "")),
            user=str(raw.get("user", "")),
            timestamp=str(raw.get("timestamp", "")),
            comment=str(raw.get("comment") or ""),
            tags=tuple(raw.get("tags") or ()),
            old_size=int(raw.get("old_size", raw.get("oldlen", 0)) or 0),
            new_size=int(raw.get("new_size", raw.get("newlen", 0)) or 0),
            ns=int(raw.get("ns", 0) or 0),
            pageid=int(raw.get("pageid", 0) or 0),
            is_new=bool(raw.get("is_new", raw.get("new", False))),
            is_minor=bool(raw.get("is_minor", raw.get("minor", False))),
            is_anon=bool(raw.get("is_anon", raw.get("anon", False))),
            is_temp=bool(raw.get("is_temp", raw.get("temp", False))),
            is_bot=bool(raw.get("is_bot", raw.get("bot", False))),
            groups=tuple(raw.get("groups") or ()),
            groups_known=bool(raw.get("groups_known", False)),
            user_edit_count=(
                int(raw["user_edit_count"])
                if raw.get("user_edit_count") is not None
                else None
            ),
            source=str(raw.get("source", "live")),
            label=raw.get("label"),
            weight=float(raw.get("weight", 1.0)),
        )

    @classmethod
    def from_recentchange(cls, rc: dict) -> "Edit | None":
        if rc.get("type") not in {"edit", "new"}:
            return None
        user = str(rc.get("user", ""))
        return cls(
            revid=int(rc["revid"]),
            parentid=int(rc.get("old_revid", 0) or 0),
            title=str(rc.get("title", "")),
            user=user,
            timestamp=str(rc.get("timestamp", "")),
            comment=str(rc.get("comment") or ""),
            tags=tuple(rc.get("tags") or ()),
            old_size=int(rc.get("oldlen", 0) or 0),
            new_size=int(rc.get("newlen", 0) or 0),
            ns=int(rc.get("ns", 0) or 0),
            pageid=int(rc.get("pageid", 0) or 0),
            is_new=rc.get("type") == "new",
            is_minor=bool(rc.get("minor", False)),
            is_anon=bool(rc.get("anon", False)),
            is_temp=bool(rc.get("temp", False)) or user.startswith("~"),
            is_bot=bool(rc.get("bot", False)),
            groups=(),
            groups_known=False,
            source="live",
        )

    def to_dict(self) -> dict:
        return {
            "revid": self.revid,
            "parentid": self.parentid,
            "title": self.title,
            "user": self.user,
            "timestamp": self.timestamp,
            "comment": self.comment,
            "tags": list(self.tags),
            "old_size": self.old_size,
            "new_size": self.new_size,
            "ns": self.ns,
            "pageid": self.pageid,
            "is_new": self.is_new,
            "is_minor": self.is_minor,
            "is_anon": self.is_anon,
            "is_temp": self.is_temp,
            "is_bot": self.is_bot,
            "groups": list(self.groups),
            "groups_known": self.groups_known,
            "user_edit_count": self.user_edit_count,
            "source": self.source,
            "label": self.label,
            "weight": self.weight,
        }


@dataclass
class Decision:
    """Result of the safety policy for one edit."""

    action: str  # revert | review | skip | alert
    score: float
    reasons: list[str] = field(default_factory=list)
    rule_flags: list[str] = field(default_factory=list)
    lta_rules: tuple[str, ...] = ()
    threshold: float = 0.0


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_timestamp(value: str) -> datetime:
    """Parse a MediaWiki ISO-8601 timestamp (``...Z``) safely."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return utc_now()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
