"""Research helper: parse the zhwiki LTA index into a reviewable JSON file.

The runtime does *not* load this output automatically.  A human should review
names/IPs/targets before turning any of them into a rule in
``config/lta_rules.toml``.  This is intentional: LTA pages are written for
humans, and a naive parser can turn a passing mention into a false match.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from vandalbot.config import AuthConfig, WikiConfig, load_config
from vandalbot.wiki import MediaWikiClient

ENTRY_RE = re.compile(r"\{\{/entry\|(.+?)\}\}", re.S)
LINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
LTA_LINK_RE = re.compile(r"\[\[(?:Wikipedia:)?(?:持续出没的破坏者|持續出沒的破壞者)/([^\]|]+)")
SHORTCUT_RE = re.compile(r"\[\[LTA:([^\]|]+)")


def _clean(cell: str) -> str:
    cell = LINK_RE.sub(lambda m: m.group(2) or m.group(1), cell)
    cell = re.sub(r"<[^>]+>", "", cell)
    cell = re.sub(r"\{\{[^{}]*\}\}", "", cell)
    return re.sub(r"\s+", " ", cell).strip()


def _split_params(body: str) -> list[str]:
    """Split template parameters on | outside [[...]] and {{...}}."""
    parts: list[str] = []
    current: list[str] = []
    link_depth = 0
    template_depth = 0
    for char in body:
        if char == "[" and "".join(current[-1:]) == "[":
            link_depth += 1
        elif char == "]" and "".join(current[-1:]) == "]" and link_depth:
            link_depth -= 1
        elif char == "{" and "".join(current[-1:]) == "{":
            template_depth += 1
        elif char == "}" and "".join(current[-1:]) == "}" and template_depth:
            template_depth -= 1
        if char == "|" and link_depth == 0 and template_depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def parse_index(wikitext: str) -> list[dict]:
    entries: list[dict] = []
    for match in ENTRY_RE.finditer(wikitext):
        params = _split_params(match.group(1))
        if not params:
            continue
        name = params[0].strip()
        description = _clean(params[1]) if len(params) > 1 else ""
        shortcuts: list[str] = []
        for param in params[2:]:
            param = param.strip()
            if param.startswith("SC="):
                shortcuts.append(param[3:].strip())
            elif param.startswith("SC") and "=" in param:
                shortcuts.append(param.split("=", 1)[1].strip())
        profile = name.removeprefix("User:").strip()
        entries.append(
            {
                "profile": profile,
                "name": name,
                "shortcuts": [s for s in shortcuts if s],
                "description": description,
            }
        )
    return entries

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--out", default="data/lta_index.json")
    args = parser.parse_args(argv)
    try:
        wiki = load_config(args.config).wiki
    except Exception:
        wiki = WikiConfig()
    client = MediaWikiClient(wiki, AuthConfig(mode="none"), allow_writes=False)
    data = client._request(
        {"action": "parse", "page": "Wikipedia:持续出没的破坏者", "prop": "wikitext"}
    )
    wikitext = data["parse"]["wikitext"]
    entries = parse_index(wikitext)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"parsed {len(entries)} LTA entries -> {out}")
    for entry in entries[:10]:
        print(" ", entry["profile"] or entry["shortcuts"], "|", entry["description"][:80])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
