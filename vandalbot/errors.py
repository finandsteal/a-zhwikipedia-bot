"""Shared exception types."""

from __future__ import annotations


class BotError(Exception):
    """Base class for expected bot failures."""


class ConfigError(BotError):
    """The configuration file is missing, malformed, or unsafe."""


class WikiError(BotError):
    """A MediaWiki API call failed."""

    def __init__(self, message: str, *, code: str | None = None,
                 info: str | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.code = code
        self.info = info
        self.retry_after = retry_after


class ModelError(BotError):
    """The model or its feature metadata could not be loaded."""


class SafetyError(BotError):
    """A write was refused by a safeguard."""
