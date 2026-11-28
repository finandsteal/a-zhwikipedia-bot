"""Harvest accepted reports from zh.wikipedia's VIP monthly archives.

The VIP (当前的破坏) archive is a high-precision source of *reported* vandalism.
We keep only entries with a blocking/locking disposition and extract the diff
links cited in the report.  The dataset builder later verifies that each diff
was actually made by the reported account or IP range.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path

from vandalbot.config import AuthConfig, WikiConfig, load_config
from vandalbot.errors import WikiError
from vandalbot.wiki import MediaWikiClient

_HEADING_RE = re.compile(r"^={2,6}\s*(.*?)\s*={2,6}\s*$")
_DIFF_RE = re.compile(
    r"(?:Special:Diff/|Special:diff/|diff=)(\d+)(?:/(\d+))?", re.I
)
_TAG_RE = re.compile(r"<[^>]{1,300}>")
_LINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
_EXT_RE = re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]")
_TEMPLATE_RE = re.compile(r"\{\{[^{}]{0,400}\}\}")
_DATE_RE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")

_POSITIVE = re.compile(
    r"不限期封禁|無限期封禁|无限期封禁|無限期封鎖|封禁\s*\d|封鎖\s*\d|"
    r"封禁[一二三四五六七八九十]|已封禁|已封鎖|全域锁定|全域鎖定|"
    r"禁止编辑|禁止編輯|blocked",
    re.I,
)
_NEGATIVE = re.compile(
    r"拒绝|拒絕|不处理|不處理|未封禁|未封鎖|不封禁|不封鎖|驳回|駁回|"
    r"封禁乃用以|封鎖乃用以|不需要|无需|無需|未获|未獲|不解封|解封",
    re.I,
)


@dataclass
class VipReport:
    username: str
    diff_ids: list[int]
    reason: str
    accepted: bool
    report_date: str
    source_page: str


def _clean(text: str, limit: int = 300) -> str:
    text = html.unescape(text)
    text = _TAG_RE.sub("", text)
    text = _LINK_RE.sub(lambda m: m.group(2) or m.group(1), text)
    text = _EXT_RE.sub(lambda m: m.group(1) or "", text)
    text = _TEMPLATE_RE.sub("", text)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def parse_entries(wikitext: str, source_page: str) -> list[VipReport]:
    lines = wikitext.splitlines()
    entries: list[tuple[str, list[str]]] = []
    heading: str | None = None
    body: list[str] = []
    for line in lines:
        match = _HEADING_RE.match(line)
        if match:
            if heading is not None:
                entries.append((heading, body))
            heading = match.group(1).strip()
            body = []
        elif heading is not None:
            body.append(line)
    if heading is not None:
        entries.append((heading, body))

    reports: list[VipReport] = []
    for name, body_lines in entries:
        body = "\n".join(body_lines)
        diff_ids: list[int] = []
        for match in _DIFF_RE.finditer(body):
            # Special:Diff/OLD/NEW and diff=NEW; take the last captured number.
            value = match.group(2) or match.group(1)
            if value and value.isdigit():
                diff_ids.append(int(value))
        diff_ids = list(dict.fromkeys(diff_ids))

        disposition_lines = [
            line for line in body_lines
            if re.search(r"处理|處理", line) and line.lstrip().startswith("*")
        ]
        accepted = False
        for line in disposition_lines:
            if _NEGATIVE.search(line):
                accepted = False
            elif _POSITIVE.search(line):
                accepted = True

        reason_lines: list[str] = []
        for line in body_lines:
            stripped = line.lstrip("*").strip()
            if not stripped:
                continue
            if any(
                marker in stripped
                for marker in (
                    "发现人", "發現人", "处理：", "處理：", "User:", "用户:",
                    "用戶:", "Special:Contributions", "template-Vandal",
                    "plainlinks", "存档页", "存檔頁",
                )
            ):
                continue
            cleaned = _clean(stripped)
            if cleaned:
                reason_lines.append(cleaned)
            if len(reason_lines) >= 3:
                break
        date_match = _DATE_RE.search(body)
        report_date = (
            f"{date_match.group(1)}-{int(date_match.group(2)):02d}-{int(date_match.group(3)):02d}"
            if date_match
            else ""
        )
        reports.append(
            VipReport(
                username=name.removeprefix("User:").strip(),
                diff_ids=diff_ids,
                reason=" ".join(reason_lines),
                accepted=accepted,
                report_date=report_date,
                source_page=source_page,
            )
        )
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--start", default="2026-06", help="YYYY-MM")
    parser.add_argument("--end", default="2026-11", help="YYYY-MM")
    parser.add_argument("--out", default="data/vip_reports.jsonl")
    parser.add_argument("--cache-dir", default="data/vip")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        wiki = config.wiki
    except Exception:
        wiki = WikiConfig()
    client = MediaWikiClient(wiki, AuthConfig(mode="none"), allow_writes=False)

    start_year, start_month = map(int, args.start.split("-"))
    end_year, end_month = map(int, args.end.split("-"))
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_reports: list[VipReport] = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        page = f"Wikipedia:当前的破坏/存档/{year}年{month}月"
        cache = cache_dir / f"{year}-{month:02d}.wikitext"
        if cache.is_file():
            wikitext = cache.read_text(encoding="utf-8")
        else:
            try:
                data = client._request(
                    {"action": "parse", "page": page, "prop": "wikitext"}
                )
                wikitext = data["parse"]["wikitext"]
                cache.write_text(wikitext, encoding="utf-8")
            except (WikiError, KeyError) as exc:
                print(f"skip {page}: {exc}")
                wikitext = ""
        if wikitext:
            reports = parse_entries(wikitext, page)
            accepted = [r for r in reports if r.accepted and r.diff_ids]
            print(f"{page}: entries={len(reports)} accepted_with_diffs={len(accepted)}")
            all_reports.extend(reports)
        month += 1
        if month > 12:
            month = 1
            year += 1

    with out_path.open("w", encoding="utf-8") as fh:
        for report in all_reports:
            fh.write(json.dumps(report.__dict__, ensure_ascii=False) + "\n")
    accepted = [r for r in all_reports if r.accepted and r.diff_ids]
    print(
        f"wrote {len(all_reports)} reports ({len(accepted)} accepted with diffs) "
        f"to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
