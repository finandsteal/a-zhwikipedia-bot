"""Collect extended-confirmed misclassification feedback from a talk page.

Each report section must contain a diff link and a resolved ``template:yes``
(confirmed misreport) or ``template:no`` (not a misreport) tag.  A tag only
counts when the revision that added it was made by a user in one of
``feedback.allowed_groups``.  The talk page history is used for attribution so
later edits cannot steal credit for the tag.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from vandalbot.config import AuthConfig, FeedbackConfig, load_config
from vandalbot.feedback import parse_feedback_tags
from vandalbot.wiki import MediaWikiClient

MAX_ARCHIVE_PAGES = 200


def _revision_content(revision: dict) -> str:
    slots = revision.get("slots") or {}
    if not isinstance(slots, dict):
        return ""
    main = slots.get("main") or {}
    return str(main.get("content") or "")


def _page_history(
    client: MediaWikiClient,
    title: str,
    max_revisions: int,
) -> list[dict]:
    """Fetch up to ``max_revisions`` revisions, newest first, with content."""
    params: dict[str, Any] = {
        "action": "query",
        "prop": "revisions",
        "titles": title,
        "rvlimit": "50",
        "rvprop": "ids|timestamp|user|comment|content",
        "rvslots": "main",
    }
    revisions: list[dict] = []
    continuation: dict[str, Any] = {}
    while len(revisions) < max_revisions:
        data = client._request({**params, **continuation})
        pages = data.get("query", {}).get("pages", [])
        if not pages:
            break
        page = pages[0]
        if page.get("missing") or page.get("invalid"):
            break
        revisions.extend(page.get("revisions", []) or [])
        continuation = data.get("continue") or {}
        if not continuation:
            break
    return revisions[:max_revisions]


def _list_subpages(client: MediaWikiClient, title: str) -> list[str]:
    page = client.get_page(title)
    if page is None:
        return []
    namespace = page.get("ns", 3)
    params: dict[str, Any] = {
        "action": "query",
        "list": "allpages",
        "apprefix": title + "/",
        "apnamespace": str(namespace),
        "aplimit": "50",
    }
    titles: list[str] = []
    continuation: dict[str, Any] = {}
    while len(titles) < MAX_ARCHIVE_PAGES:
        data = client._request({**params, **continuation})
        titles.extend(
            item.get("title", "")
            for item in data.get("query", {}).get("allpages", [])
            if item.get("title")
        )
        continuation = data.get("continue") or {}
        if not continuation:
            break
    return titles[:MAX_ARCHIVE_PAGES]


def _history_events(
    client: MediaWikiClient,
    title: str,
    feedback: FeedbackConfig,
) -> list[dict]:
    revisions = list(
        reversed(_page_history(client, title, feedback.max_history_revisions))
    )
    events: list[dict] = []
    previous: set[tuple[int, str]] = set()
    for revision in revisions:
        tags = parse_feedback_tags(
            _revision_content(revision),
            yes_template=feedback.yes_template,
            no_template=feedback.no_template,
        )
        current = {(tag.revid, tag.kind) for tag in tags}
        for revid, kind in sorted(current - previous):
            events.append(
                {
                    "revid": revid,
                    "kind": kind,
                    "page": title,
                    "tagged_by": str(revision.get("user", "")),
                    "tagged_at": str(revision.get("timestamp", "")),
                    "revision": int(revision.get("revid", 0) or 0),
                }
            )
        previous = current
    return events


def collect_feedback(
    config,
    client: MediaWikiClient | None = None,
) -> list[dict]:
    """Return one label record per valid, currently-present feedback tag."""
    feedback = config.feedback
    if client is None:
        client = MediaWikiClient(
            config.wiki, AuthConfig(mode="none"), allow_writes=False
        )

    pages = [feedback.talk_page]
    if feedback.include_archives:
        pages.extend(_list_subpages(client, feedback.talk_page))
    # Keep order, drop duplicates.
    pages = list(dict.fromkeys(title for title in pages if title))

    current_keys: set[tuple[int, str]] = set()
    pages_with_tags: list[str] = []
    for title in pages:
        page = client.get_page(title)
        if page is None:
            continue
        content = str(page.get("content") or "")
        tags = parse_feedback_tags(
            content,
            yes_template=feedback.yes_template,
            no_template=feedback.no_template,
        )
        if tags:
            pages_with_tags.append(title)
            current_keys.update((tag.revid, tag.kind) for tag in tags)
    if not current_keys:
        return []

    # The talk-page history is always scanned: archived threads may have been
    # tagged there before the archive bot copied them onto an archive page.
    history_pages = [feedback.talk_page]
    history_pages.extend(
        title for title in pages_with_tags if title != feedback.talk_page
    )
    events: list[dict] = []
    for title in history_pages:
        events.extend(_history_events(client, title, feedback))

    by_target: dict[int, list[dict]] = {}
    for event in events:
        if (event["revid"], event["kind"]) not in current_keys:
            continue
        by_target.setdefault(event["revid"], []).append(event)
    if not by_target:
        return []

    taggers = sorted(
        {
            event["tagged_by"]
            for group in by_target.values()
            for event in group
            if event["tagged_by"]
        }
    )
    users = client.get_user_info(taggers) if taggers else {}
    allowed = {group.casefold() for group in feedback.allowed_groups}
    valid_records: list[dict] = []
    for revid, target_events in sorted(by_target.items()):
        eligible: list[dict] = []
        for event in target_events:
            info = users.get(event["tagged_by"], {})
            groups = {str(group).casefold() for group in info.get("groups", [])}
            if groups & allowed:
                eligible.append(event)
        if not eligible:
            continue
        eligible.sort(key=lambda item: item["tagged_at"])
        latest = eligible[-1]
        latest_time = latest["tagged_at"]
        same_time_kinds = {
            event["kind"] for event in eligible if event["tagged_at"] == latest_time
        }
        if len(same_time_kinds) > 1:
            continue
        kind = latest["kind"]
        valid_records.append(
            {
                "revid": int(revid),
                "label": feedback.yes_label if kind == "yes" else feedback.no_label,
                "template": kind,
                "tagged_by": latest["tagged_by"],
                "tagged_at": latest_time,
                "page": latest["page"],
                "source": "talk_feedback",
            }
        )
    return valid_records


def load_feedback_labels(path: str | Path) -> list[dict]:
    source = Path(path)
    if not source.is_file():
        return []
    records: list[dict] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def write_feedback_labels(path: str | Path, records: list[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--out", default="data/feedback_labels.jsonl")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    records = collect_feedback(config)
    write_feedback_labels(args.out, records)
    bad = sum(1 for record in records if record["label"] == "bad")
    good = sum(1 for record in records if record["label"] == "good")
    print(f"wrote {len(records)} feedback labels -> {args.out} (bad={bad}, good={good})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
