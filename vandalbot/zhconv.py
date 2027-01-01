"""Small internal OpenCC helper for Simplified/Traditional display conversion."""

from __future__ import annotations

from opencc import OpenCC

_S2T = OpenCC("s2t")
_T2S = OpenCC("t2s")


def to_simplified(text: str | None) -> str:
    return _T2S.convert(text or "")


def to_traditional(text: str | None) -> str:
    return _S2T.convert(text or "")


def convert_text(text: str | None, script: str = "original") -> str:
    if script == "simplified":
        return to_simplified(text)
    if script == "traditional":
        return to_traditional(text)
    return text or ""
