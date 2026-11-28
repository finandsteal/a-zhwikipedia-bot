"""Small, auditable lexicons for rule features.

These lists are *features*, never verdicts.  They are intentionally limited to
generic insults, threats, and spam vocabulary.  Political, religious, and
ethnic terms are deliberately excluded: they are frequently legitimate article
content and would create a biased classifier.
"""

from __future__ import annotations

import re

PROFANITY: tuple[str, ...] = (
    "傻逼", "傻b", "沙比", "煞笔", "智障", "脑残", "腦殘", "弱智", "废物", "廢物",
    "去死", "吃屎", "屎", "垃圾", "狗屎", "混蛋", "王八蛋", "贱人", "賤人",
    "操你", "肏", "幹你", "干你", "妈的", "媽的", "你妈", "你媽", "草泥马", "草泥馬",
    "fuck", "shit", "bitch", "asshole", "retard", "moron", "idiot",
)

THREAT: tuple[str, ...] = (
    "杀死你", "殺死你", "杀了你", "殺了你", "弄死你", "打死你", "砍死你",
    "死亡威胁", "死亡威脅", "让你死", "讓你死", "炸死", "炸弹", "炸彈",
    "枪杀", "槍殺", "强奸", "強姦", "性侵", "人肉", "开盒", "開盒",
    "kill you", "death threat", "rape", "doxx", "shoot you",
)

SPAM: tuple[str, ...] = (
    "加微信", "加我微信", "微信号", "代购", "代購", "优惠", "優惠", "促销", "促銷",
    "免费领取", "免費領取", "点击链接", "點擊鏈接", "联系客服", "聯繫客服",
    "赚钱", "賺錢", "兼职", "兼職", "贷款", "貸款", "办证", "辦證",
    "赌博", "賭博", "博彩", "色情", "约炮", "約炮", "一夜情",
    "发票", "發票", "代理", "招商", "加盟", "保健品", "壮阳", "壯陽",
    "telegram", "whatsapp", "加qq", "加line",
)

# Structural vandalism markers; weaker than the lists above.
VANDAL_MARKERS: tuple[str, ...] = (
    "破坏", "破壞", "恶搞", "惡搞", "开玩笑", "開玩笑", "测试", "測試",
    "无聊", "無聊", "哈哈哈哈", "呵呵", "去死吧", "滚出", "滾出",
    "此条目不真实", "此條目不真實", "已删除", "已刪除",
)


def _alternation(words: tuple[str, ...]) -> re.Pattern[str]:
    escaped = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile("|".join(escaped), re.I)


PROFANITY_RE = _alternation(PROFANITY)
THREAT_RE = _alternation(THREAT)
SPAM_RE = _alternation(SPAM)
VANDAL_RE = _alternation(VANDAL_MARKERS)


def count_hits(pattern: re.Pattern[str], text: str, cap: int = 8) -> int:
    if not text:
        return 0
    return min(cap, sum(1 for _ in pattern.finditer(text)))
