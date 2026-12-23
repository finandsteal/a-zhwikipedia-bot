"""Feature extraction: character-level tokens + interpretable numeric signals."""

from __future__ import annotations

import ipaddress
import math
import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import timezone

import numpy as np

from .diff import DiffText
from .lexicons import (
    PROFANITY_RE,
    SPAM_RE,
    THREAT_RE,
    VANDAL_RE,
    count_hits,
)
from .types import Edit, parse_timestamp

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_TOKEN_RE = re.compile(
    rf"https?://\S+|[\w.+-]+@[\w.-]+|[{_CJK}]|[A-Za-z]+|\d+|[\u3000-\u303f\uff00-\uffef]|[^\s]"
)
_URL_RE = re.compile(r"https?://\S+", re.I)
_CJK_RE = re.compile(rf"[{_CJK}]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
_DATE_RE = re.compile(r"\d{4}\s*年\s*\d{1,2}\s*月|\d{4}-\d{1,2}-\d{1,2}")
_REF_OPEN_RE = re.compile(r"<ref\b", re.I)
_CITE_RE = re.compile(r"\{\{\s*(?:cite|citation|sfn|harvnb)", re.I)
_CATEGORY_RE = re.compile(r"\[\[\s*(?:Category|分類|分类)\s*:", re.I)
_HEADING_RE = re.compile(r"^\s*(={2,6})\s*(.+?)\s*\1\s*$", re.M)
_TEMPLATE_OPEN_RE = re.compile(r"\{\{")
_MAINTENANCE_RE = re.compile(
    r"\{\{\s*(?:cleanup|notability|refimprove|unreferenced|copyedit|delete|"
    r"citation needed|cn|fcn|pov|advert|blp|orphan|stub|update|expand)",
    re.I,
)
_TABLE_OPEN_RE = re.compile(r"\{\|")

# Order is part of the on-disk feature metadata contract: append, never reorder.
NUMERIC_FEATURES: tuple[str, ...] = (
    "delta_log",
    "delta_sign",
    "old_size_log",
    "new_size_log",
    "added_chars_log",
    "removed_chars_log",
    "added_ratio",
    "removed_ratio",
    "is_new",
    "is_minor",
    "is_anon",
    "is_temp",
    "comment_len_log",
    "comment_empty",
    "comment_test",
    "comment_revert",
    "tag_mobile",
    "tag_visual",
    "tag_twinkle",
    "tag_newcomer",
    "tag_manual_revert",
    "ns",
    "title_len_log",
    "hour_sin",
    "hour_cos",
    "weekend",
    "user_len_log",
    "user_is_ip",
    "lta_match",
    "lta_target",
    "rule_profanity",
    "rule_threat",
    "rule_spam",
    "rule_vandal",
    "rule_url",
    "rule_blanking",
    "rule_ref_removal",
    "rule_category_removal",
    "rule_template_removal",
    "rule_heading_removal",
    "rule_table_removal",
    "rule_repeated_char",
    "rule_uppercase",
    "rule_digit_only",
    "rule_birth_date",
    "rule_infobox",
    "rule_short",
    "rule_risk",
)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _ZERO_WIDTH_RE.sub("", text)
    return text.replace("\u00a0", " ").replace("\u3000", " ")


def context_window(old_text: str, new_text: str, width: int = 500) -> tuple[str, str]:
    """Fast context around a change, using common prefix/suffix instead of difflib."""
    if not old_text or not new_text:
        return "", ""
    max_prefix = min(len(old_text), len(new_text))
    p = 0
    while p < max_prefix and old_text[p] == new_text[p]:
        p += 1
    s = 0
    max_suffix = min(len(old_text) - p, len(new_text) - p)
    while s < max_suffix and old_text[-1 - s] == new_text[-1 - s]:
        s += 1
    oi = max(0, p - width)
    oj = min(len(old_text), len(old_text) - s + width)
    ni = max(0, p - width)
    nj = min(len(new_text), len(new_text) - s + width)
    return old_text[oi:oj][:2000], new_text[ni:nj][:2000]


def _paragraph_blocks(text: str) -> list[str]:
    """Split wikitext into paragraphs on blank lines."""
    if not text:
        return []
    blocks: list[str] = []
    start = 0
    for match in re.finditer(r"\n\s*\n", text):
        block = text[start : match.start()].strip()
        if block:
            blocks.append(block)
        start = match.end()
    block = text[start:].strip()
    if block:
        blocks.append(block)
    return blocks


def _annotate_paragraph_pair(old: str, new: str) -> str:
    """Return old/new paragraph text with changed spans visibly marked."""
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(old[i1:i2])
        elif tag == "delete":
            parts.append(f"<DEL>{old[i1:i2]}</DEL>")
        elif tag == "insert":
            parts.append(f"<INS>{new[j1:j2]}</INS>")
        else:
            parts.append(f"<DEL>{old[i1:i2]}</DEL><INS>{new[j1:j2]}</INS>")
    return "".join(parts)


def paragraph_context(old_text: str, new_text: str, max_chars: int = 8000) -> str:
    """Return changed paragraphs with unchanged text and diff markers.

    Paragraphs are split on blank lines.  Only changed paragraphs are returned;
    within each one, unchanged text is kept and removed/added spans are wrapped
    in ``<DEL>...</DEL>`` / ``<INS>...</INS>``.  This gives the model the
    surrounding prose instead of only the isolated added/removed fragments.
    """
    if old_text == new_text:
        return ""
    old_blocks = _paragraph_blocks(old_text)
    new_blocks = _paragraph_blocks(new_text)
    matcher = difflib.SequenceMatcher(
        None, old_blocks, new_blocks, autojunk=False
    )
    changed: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":
            paired = min(i2 - i1, j2 - j1)
            for offset in range(paired):
                changed.append(
                    _annotate_paragraph_pair(
                        old_blocks[i1 + offset], new_blocks[j1 + offset]
                    )
                )
            for index in range(i1 + paired, i2):
                changed.append(f"<DEL>{old_blocks[index]}</DEL>")
            for index in range(j1 + paired, j2):
                changed.append(f"<INS>{new_blocks[index]}</INS>")
        elif tag == "delete":
            changed.extend(
                f"<DEL>{old_blocks[index]}</DEL>" for index in range(i1, i2)
            )
        elif tag == "insert":
            changed.extend(
                f"<INS>{new_blocks[index]}</INS>" for index in range(j1, j2)
            )
    text = "\n\n".join(changed)
    if max_chars and len(text) > max_chars:
        head = max_chars // 2
        tail = max_chars - head
        text = text[:head] + "\n…[段落過長，已截斷]…\n" + text[-tail:]
    return text


def tokenize(text: str, max_len: int = 220) -> list[str]:
    """Tokenize Chinese/ASCII text into chars, words, and CJK bigrams.

    Byte-pair tokenizers are better, but a character/bigram vocabulary is
    reproducible, tiny, and robust for mixed traditional/simplified Chinese.
    """
    text = normalize_text(text).lower()
    if not text:
        return []
    tokens: list[str] = []
    previous_cjk: str | None = None
    for match in _TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok.startswith(("http://", "https://")):
            tokens.append("<url>")
            previous_cjk = None
            continue
        if "@" in tok and "." in tok:
            tokens.append("<email>")
            previous_cjk = None
            continue
        if _CJK_RE.fullmatch(tok):
            tokens.append(tok)
            if previous_cjk is not None:
                tokens.append("§" + previous_cjk + tok)
            previous_cjk = tok
        else:
            tokens.append(tok)
            previous_cjk = None
    if len(tokens) > max_len:
        head = max_len * 2 // 3
        tail = max_len - head
        tokens = tokens[:head] + tokens[-tail:]
    return tokens


def _max_repeated_run(text: str) -> int:
    best = 0
    run = 0
    prev = ""
    for ch in text:
        if ch == prev:
            run += 1
        else:
            prev = ch
            run = 1
        best = max(best, run)
    return best


def _is_ip(user: str) -> bool:
    try:
        ipaddress.ip_address(user)
        return True
    except ValueError:
        return False


def _count(pattern: re.Pattern[str], text: str) -> int:
    return len(pattern.findall(text)) if text else 0


@dataclass(frozen=True)
class RuleSignals:
    values: dict[str, float]
    flags: tuple[str, ...]
    risk: float


def compute_rules(edit: Edit, diff: DiffText) -> RuleSignals:
    added = diff.added or ""
    removed = diff.removed or ""
    both = added + "\n" + removed
    title = edit.title or ""
    added_l = added.lower()

    profanity = count_hits(PROFANITY_RE, both)
    threat = count_hits(THREAT_RE, both)
    spam = count_hits(SPAM_RE, both)
    vandal = count_hits(VANDAL_RE, both)
    urls = min(5, len(_URL_RE.findall(added)))

    refs_removed = _count(_REF_OPEN_RE, removed) + _count(_CITE_RE, removed)
    refs_added = _count(_REF_OPEN_RE, added) + _count(_CITE_RE, added)
    cats_removed = _count(_CATEGORY_RE, removed)
    cats_added = _count(_CATEGORY_RE, added)
    templates_removed = _count(_TEMPLATE_OPEN_RE, removed)
    templates_added = _count(_TEMPLATE_OPEN_RE, added)
    maintenance_removed = _count(_MAINTENANCE_RE, removed)
    headings_removed = len(_HEADING_RE.findall(removed))
    headings_added = len(_HEADING_RE.findall(added))
    tables_removed = _count(_TABLE_OPEN_RE, removed)
    tables_added = _count(_TABLE_OPEN_RE, added)

    repeated = _max_repeated_run(both)
    ascii_letters = [c for c in both if ("a" <= c <= "z") or ("A" <= c <= "Z")]
    upper_ratio = (
        sum(1 for c in ascii_letters if c.isupper()) / len(ascii_letters)
        if ascii_letters
        else 0.0
    )
    non_space = [c for c in both if not c.isspace()]
    digit_like = (
        bool(non_space)
        and len(non_space) <= 40
        and sum(1 for c in non_space if c.isdigit() or c in "-/:.,()年月日") / len(non_space)
        >= 0.75
    )
    birth_related = bool(re.search(r"出生|生年|生日|逝世|去世|死亡|卒年", title))
    date_change = bool(_DATE_RE.search(both)) or bool(re.search(r"\b(1[89]|20)\d{2}\b", both))

    values = {
        "rule_profanity": min(1.0, profanity / 3.0),
        "rule_threat": min(1.0, threat / 2.0),
        "rule_spam": min(1.0, spam / 3.0),
        "rule_vandal": min(1.0, vandal / 3.0),
        "rule_url": urls / 5.0,
        "rule_blanking": 1.0 if diff.blanking else 0.0,
        "rule_ref_removal": 1.0 if refs_removed > refs_added else 0.0,
        "rule_category_removal": 1.0 if cats_removed > cats_added else 0.0,
        "rule_template_removal": 1.0
        if (templates_removed > templates_added and maintenance_removed > 0)
        else 0.0,
        "rule_heading_removal": 1.0
        if headings_removed > headings_added and headings_removed > 0
        else 0.0,
        "rule_table_removal": 1.0 if tables_removed > tables_added else 0.0,
        "rule_repeated_char": min(1.0, max(0, repeated - 5) / 15.0),
        "rule_uppercase": 1.0 if len(ascii_letters) >= 20 and upper_ratio > 0.7 else 0.0,
        "rule_digit_only": 1.0 if digit_like else 0.0,
        "rule_birth_date": 1.0 if birth_related and date_change else 0.0,
        "rule_infobox": 1.0 if "infobox" in added_l or "infobox" in removed.lower() else 0.0,
        "rule_short": 1.0 if diff.changed_chars <= 12 else 0.0,
    }

    risk = (
        0.30 * values["rule_threat"]
        + 0.20 * values["rule_profanity"]
        + 0.18 * values["rule_spam"]
        + 0.12 * values["rule_blanking"]
        + 0.08 * values["rule_vandal"]
        + 0.05 * values["rule_repeated_char"]
        + 0.04 * values["rule_url"]
        + 0.03 * values["rule_digit_only"]
    )
    values["rule_risk"] = min(1.0, risk)

    flags: list[str] = []
    for name, value in values.items():
        if value >= 0.5 and name not in {"rule_risk"}:
            flags.append(name.removeprefix("rule_"))
    return RuleSignals(values=values, flags=tuple(flags), risk=min(1.0, risk))


@dataclass
class FeatureBundle:
    added_tokens: list[str]
    removed_tokens: list[str]
    meta_tokens: list[str]
    numeric: np.ndarray
    context_tokens: list[str] = field(default_factory=list)
    rule_flags: tuple[str, ...] = ()
    rule_risk: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


def build_feature_bundle(
    edit: Edit,
    diff: DiffText,
    *,
    lta_match: float = 0.0,
    lta_target: float = 0.0,
    max_len_added: int = 220,
    max_len_removed: int = 220,
    max_len_meta: int = 96,
    max_len_context: int = 1024,
    context: str = "",
) -> FeatureBundle:
    rules = compute_rules(edit, diff)
    tags = edit.tag_set
    dt = parse_timestamp(edit.timestamp)
    hour = dt.astimezone(timezone.utc).hour
    old_size = max(0, edit.old_size)
    new_size = max(0, edit.new_size)

    numeric = {
        "delta_log": math.log1p(abs(edit.delta)),
        "delta_sign": float(np.sign(edit.delta)),
        "old_size_log": math.log1p(old_size),
        "new_size_log": math.log1p(new_size),
        "added_chars_log": math.log1p(diff.added_chars),
        "removed_chars_log": math.log1p(diff.removed_chars),
        "added_ratio": min(5.0, diff.added_chars / max(1, old_size)),
        "removed_ratio": min(5.0, diff.removed_chars / max(1, old_size)),
        "is_new": float(edit.is_new),
        "is_minor": float(edit.is_minor),
        "is_anon": float(edit.is_anon or _is_ip(edit.user)),
        "is_temp": float(edit.is_temp or edit.user.startswith("~")),
        "comment_len_log": math.log1p(len(edit.comment)),
        "comment_empty": float(not edit.comment.strip()),
        "comment_test": float(bool(re.search(r"(?i)test|测试|測試", edit.comment))),
        "comment_revert": float(
            bool(re.search(r"(?i)(回退|撤銷|撤销|rv\b|revert|undo)", edit.comment))
        ),
        "tag_mobile": float(any("mobile" in t for t in tags)),
        "tag_visual": float(any("visualeditor" in t for t in tags)),
        "tag_twinkle": float("twinkle" in tags),
        "tag_newcomer": float(any("newcomer" in t for t in tags)),
        "tag_manual_revert": float(
            bool({"mw-undo", "mw-rollback", "mw-manual-revert"} & tags)
        ),
        "ns": float(edit.ns),
        "title_len_log": math.log1p(len(edit.title)),
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "weekend": float(dt.weekday() >= 5),
        "user_len_log": math.log1p(len(edit.user)),
        "user_is_ip": float(_is_ip(edit.user)),
        "lta_match": float(lta_match),
        "lta_target": float(lta_target),
    }
    numeric.update(rules.values)

    ordered = np.asarray([numeric[name] for name in NUMERIC_FEATURES], dtype=np.float32)

    meta_text = f"{edit.comment} {edit.title}"
    return FeatureBundle(
        added_tokens=tokenize(diff.added, max_len_added),
        removed_tokens=tokenize(diff.removed, max_len_removed),
        meta_tokens=tokenize(meta_text, max_len_meta),
        numeric=ordered,
        context_tokens=tokenize(context, max_len_context),
        rule_flags=rules.flags,
        rule_risk=rules.risk,
    )


def numeric_feature_index(name: str) -> int:
    return NUMERIC_FEATURES.index(name)


def numeric_feature_names() -> list[str]:
    """Public, stable accessor (the tuple itself stays append-only)."""
    return list(NUMERIC_FEATURES)
