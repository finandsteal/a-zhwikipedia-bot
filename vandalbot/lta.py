"""Long-term-abuse (LTA) watchlist matching.

LTA pages describe *patterns*, not proof.  A match is therefore only a review
priority signal: it never authorizes a revert by itself.  This avoids turning a
rename, a shared IP range, or a copied edit summary into an automatic block of
good-faith editors.
"""

from __future__ import annotations

import ipaddress
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Pattern

from .types import Edit


@dataclass(frozen=True)
class LtaRule:
    id: str
    description: str = ""
    weight: float = 0.5
    username_regex: str | None = None
    summary_regex: str | None = None
    title_regex: str | None = None
    ip_cidrs: tuple[str, ...] = ()
    _username: Pattern[str] | None = field(default=None, repr=False, compare=False)
    _summary: Pattern[str] | None = field(default=None, repr=False, compare=False)
    _title: Pattern[str] | None = field(default=None, repr=False, compare=False)
    _networks: tuple[ipaddress._BaseNetwork, ...] = field(
        default=(), repr=False, compare=False
    )


@dataclass(frozen=True)
class LtaMatch:
    score: float = 0.0
    rule_ids: tuple[str, ...] = ()
    target_hit: bool = False

    @property
    def matched(self) -> bool:
        return bool(self.rule_ids)


def _compile(pattern: str | None, rule_id: str, field_name: str) -> Pattern[str] | None:
    if not pattern:
        return None
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"LTA rule {rule_id!r}: invalid {field_name}: {exc}") from exc


def load_rules(path: str | Path) -> list[LtaRule]:
    source = Path(path)
    if not source.is_file():
        return []
    raw = tomllib.loads(source.read_text(encoding="utf-8"))
    rules: list[LtaRule] = []
    for index, item in enumerate(raw.get("rule", [])):
        rule_id = str(item.get("id") or f"rule-{index}")
        networks: list[ipaddress._BaseNetwork] = []
        for cidr in item.get("ip_cidrs", []) or []:
            try:
                networks.append(ipaddress.ip_network(cidr, strict=False))
            except ValueError as exc:
                raise ValueError(f"LTA rule {rule_id!r}: invalid CIDR {cidr!r}") from exc
        rules.append(
            LtaRule(
                id=rule_id,
                description=str(item.get("description", "")),
                weight=float(item.get("weight", 0.5)),
                username_regex=item.get("username_regex"),
                summary_regex=item.get("summary_regex"),
                title_regex=item.get("title_regex"),
                ip_cidrs=tuple(item.get("ip_cidrs", []) or []),
                _username=_compile(item.get("username_regex"), rule_id, "username_regex"),
                _summary=_compile(item.get("summary_regex"), rule_id, "summary_regex"),
                _title=_compile(item.get("title_regex"), rule_id, "title_regex"),
                _networks=tuple(networks),
            )
        )
    return rules


class LtaMatcher:
    def __init__(self, rules: list[LtaRule], *, enabled: bool = True):
        self.rules = rules
        self.enabled = enabled
        self._ip_cache: dict[str, ipaddress._BaseAddress | None] = {}

    @classmethod
    def from_path(cls, path: str | Path, *, enabled: bool = True) -> "LtaMatcher":
        return cls(load_rules(path), enabled=enabled)

    def _ip(self, value: str) -> ipaddress._BaseAddress | None:
        if value not in self._ip_cache:
            try:
                self._ip_cache[value] = ipaddress.ip_address(value)
            except ValueError:
                self._ip_cache[value] = None
        return self._ip_cache[value]

    def match(self, edit: Edit) -> LtaMatch:
        if not self.enabled or not self.rules:
            return LtaMatch()
        matched: list[str] = []
        best = 0.0
        target = False
        ip = self._ip(edit.user)
        for rule in self.rules:
            hit = False
            if rule._username and rule._username.search(edit.user):
                hit = True
            if rule._summary and rule._summary.search(edit.comment or ""):
                hit = True
            if rule._title and rule._title.search(edit.title or ""):
                # A topic/title match is only a target hit; on its own it must
                # not label an editor as an LTA account.
                target = True
            if ip is not None and rule._networks:
                if any(ip.version == net.version and ip in net for net in rule._networks):
                    hit = True
            if hit:
                matched.append(rule.id)
                best = max(best, rule.weight)
        return LtaMatch(score=min(1.0, best), rule_ids=tuple(matched), target_hit=target)
