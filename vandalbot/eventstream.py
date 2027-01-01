"""Wikimedia EventStreams watcher used as a low-latency daemon wakeup."""

from __future__ import annotations

import json
import logging
import threading
import time

import requests

from .config import Config

LOG = logging.getLogger("vandalbot")


def event_matches(event: dict, namespaces: set[int]) -> bool:
    return (
        event.get("wiki") == "zhwiki"
        and event.get("namespace") in namespaces
        and event.get("type") in {"edit", "new"}
        and not bool(event.get("bot"))
    )


class RecentChangeWatcher:
    """Listen to EventStreams and wake the polling loop on candidate edits.

    RecentChanges remains the authority for tags and revision metadata; this
    thread only reduces the 10-second poll wait.
    """

    def __init__(self, config: Config, wakeup: threading.Event):
        self.config = config
        self.wakeup = wakeup
        self.namespaces = set(config.policy.namespaces)
        self._stop = threading.Event()
        self._last_wake = 0.0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="eventstream-watcher", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _run(self) -> None:
        cfg = self.config.feed
        headers = {
            "User-Agent": self.config.wiki.user_agent,
            "Accept": "text/event-stream",
        }
        while not self._stop.is_set():
            try:
                with requests.get(
                    cfg.eventstream_url,
                    headers=headers,
                    stream=True,
                    timeout=(10.0, 60.0),
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines(decode_unicode=True):
                        if self._stop.is_set():
                            return
                        if not line or not line.startswith("data:"):
                            continue
                        try:
                            event = json.loads(line[5:].strip())
                        except json.JSONDecodeError:
                            continue
                        if event_matches(event, self.namespaces):
                            self._trigger()
            except requests.RequestException as exc:
                LOG.warning("EventStreams connection lost: %s", exc)
            except Exception as exc:  # pragma: no cover - defensive
                LOG.warning("EventStreams watcher error: %s", exc)
            if self._stop.wait(cfg.reconnect_seconds):
                return

    def _trigger(self) -> None:
        now = time.monotonic()
        if now - self._last_wake < self.config.feed.wakeup_min_interval_seconds:
            return
        self._last_wake = now
        self.wakeup.set()
