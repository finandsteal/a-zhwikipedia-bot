"""Minimal MediaWiki API client with conservative retry and auth handling."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterator
from typing import Any

import requests

from .config import AuthConfig, WikiConfig
from .errors import SafetyError, WikiError

_BOTS_RE = re.compile(r"\{\{\s*(nobots|bots)\s*(?:\|([^}]*))?\}\}", re.I)


class MediaWikiClient:
    def __init__(
        self,
        wiki: WikiConfig,
        auth: AuthConfig,
        *,
        allow_writes: bool = False,
        session: requests.Session | None = None,
    ):
        self.wiki = wiki
        self.auth = auth
        self.allow_writes = allow_writes
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": wiki.user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json",
            }
        )
        self._last_request = 0.0
        self._csrf: str | None = None
        self._logged_in = False
        self._login()

    # ------------------------------------------------------------- transport
    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.wiki.min_interval:
            time.sleep(self.wiki.min_interval - elapsed)

    def _request(
        self,
        params: dict[str, Any],
        *,
        method: str = "GET",
        authenticated: bool = True,
        retries: int | None = None,
    ) -> dict:
        retries = self.wiki.retries if retries is None else retries
        payload = {
            **params,
            "format": "json",
            "formatversion": "2",
            "maxlag": str(self.wiki.maxlag),
        }
        if authenticated and self._logged_in:
            payload.setdefault("assert", "user")
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            self._throttle()
            try:
                if method == "POST":
                    response = self.session.post(
                        self.wiki.api_url, data=payload, timeout=self.wiki.timeout
                    )
                else:
                    response = self.session.get(
                        self.wiki.api_url, params=payload, timeout=self.wiki.timeout
                    )
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(min(8.0, 0.8 * (2 ** attempt)))
                continue
            finally:
                self._last_request = time.monotonic()

            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else min(
                    10.0, 1.0 * (2 ** attempt)
                )
                last_error = WikiError(
                    f"HTTP {response.status_code} from MediaWiki",
                    retry_after=delay,
                )
                time.sleep(delay)
                continue
            if response.status_code != 200:
                raise WikiError(f"HTTP {response.status_code} from MediaWiki")
            try:
                data = response.json()
            except ValueError as exc:
                raise WikiError("MediaWiki returned non-JSON") from exc

            if "error" in data:
                err = data["error"]
                code = str(err.get("code", ""))
                if code in {"maxlag", "ratelimited", "readonly"} and attempt < retries:
                    delay = float(err.get("lag", 1)) + 1.0 if code == "maxlag" else 2.0 ** attempt
                    time.sleep(min(10.0, delay))
                    last_error = WikiError(err.get("info", code), code=code)
                    continue
                raise WikiError(
                    err.get("info", "MediaWiki API error"),
                    code=code,
                    info=err.get("info"),
                )
            return data
        raise WikiError(f"MediaWiki request failed after retries: {last_error}")

    # ------------------------------------------------------------------- auth
    def _login(self) -> None:
        mode = self.auth.mode
        if mode == "none":
            return
        if mode == "oauth2":
            token = os.environ.get(self.auth.token_env)
            if not token:
                raise WikiError(
                    f"OAuth2 token is missing; set {self.auth.token_env}", code="auth"
                )
            self.session.headers["Authorization"] = f"Bearer {token}"
            self._logged_in = True
            return
        if mode == "botpassword":
            username = os.environ.get(self.auth.username_env)
            password = os.environ.get(self.auth.password_env)
            if not username or not password:
                raise WikiError(
                    f"bot password credentials missing; set {self.auth.username_env} "
                    f"and {self.auth.password_env}",
                    code="auth",
                )
            token_data = self._request(
                {"action": "query", "meta": "tokens", "type": "login"},
                authenticated=False,
            )
            login_token = token_data["query"]["tokens"]["logintoken"]
            result = self._request(
                {
                    "action": "login",
                    "lgname": username,
                    "lgpassword": password,
                    "lgtoken": login_token,
                },
                method="POST",
                authenticated=False,
            )
            if result.get("login", {}).get("result") != "Success":
                raise WikiError("bot password login failed", code="auth")
            self._logged_in = True
            return
        raise WikiError(f"unsupported auth mode: {mode}", code="auth")

    def whoami(self) -> dict:
        data = self._request({"action": "query", "meta": "userinfo"})
        return data.get("query", {}).get("userinfo", {})

    def csrf_token(self) -> str:
        if self._csrf:
            return self._csrf
        data = self._request({"action": "query", "meta": "tokens", "type": "csrf"})
        token = data.get("query", {}).get("tokens", {}).get("csrftoken")
        if not token:
            raise WikiError("could not obtain a CSRF token", code="token")
        self._csrf = token
        return token

    # ------------------------------------------------------------------- read
    def recent_changes(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        namespaces: tuple[int, ...] = (0,),
        show: str = "!bot",
        tag: str | None = None,
        limit: int = 500,
        max_items: int = 10_000,
    ) -> Iterator[dict]:
        params: dict[str, Any] = {
            "action": "query",
            "list": "recentchanges",
            "rcprop": "ids|title|user|timestamp|comment|sizes|tags|flags",
            "rclimit": str(min(500, max(1, limit))),
            "rcdir": "older",
            "rcshow": show,
            "rcnamespace": "|".join(str(ns) for ns in namespaces),
        }
        if start:
            params["rcstart"] = start
        if end:
            params["rcend"] = end
        if tag:
            params["rctag"] = tag
        seen = 0
        cont: dict[str, Any] = {}
        while True:
            data = self._request({**params, **cont})
            for rc in data.get("query", {}).get("recentchanges", []):
                yield rc
                seen += 1
                if seen >= max_items:
                    return
            cont = data.get("continue") or {}
            if not cont:
                return

    def get_revisions(self, revids: list[int], *, content: bool = True) -> dict[int, dict]:
        """Fetch revisions by id in batches, returning a revid -> dict mapping."""
        out: dict[int, dict] = {}
        if not revids:
            return out
        unique = list(dict.fromkeys(int(r) for r in revids if r))
        batch_size = 25 if content else 50
        revprop = "ids|parentid|timestamp|user|comment|size|sha1|tags|flags"
        if content:
            revprop += "|content"
        for start in range(0, len(unique), batch_size):
            chunk = unique[start:start + batch_size]
            params: dict[str, Any] = {
                "action": "query",
                "prop": "revisions",
                "revids": "|".join(str(r) for r in chunk),
                "rvprop": revprop,
            }
            if content:
                params["rvslots"] = "main"
            data = self._request(params)
            for page in data.get("query", {}).get("pages", []):
                if page.get("missing") or page.get("invalid"):
                    continue
                for rev in page.get("revisions", []):
                    revid = int(rev.get("revid", 0))
                    if not revid:
                        continue
                    info = {
                        "revid": revid,
                        "parentid": int(rev.get("parentid", 0) or 0),
                        "title": page.get("title", ""),
                        "pageid": int(page.get("pageid", 0) or 0),
                        "ns": int(page.get("ns", 0) or 0),
                        "timestamp": rev.get("timestamp", ""),
                        "user": rev.get("user", ""),
                        "comment": rev.get("comment", ""),
                        "size": int(rev.get("size", 0) or 0),
                        "sha1": rev.get("sha1", ""),
                        "tags": rev.get("tags", []),
                        "is_anon": bool(rev.get("anon", False)),
                        "is_minor": bool(rev.get("minor", False)),
                    }
                    if content:
                        slots = rev.get("slots", {})
                        main = slots.get("main", {}) if isinstance(slots, dict) else {}
                        info["content"] = main.get("content")
                    out[revid] = info
        return out

    def get_page(self, title: str) -> dict | None:
        data = self._request(
            {
                "action": "query",
                "prop": "info|revisions",
                "titles": title,
                "inprop": "protection",
                "rvprop": "ids|timestamp|user|comment|size|sha1|content",
                "rvslots": "main",
                "rvlimit": "1",
            }
        )
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or pages[0].get("invalid"):
            return None
        page = pages[0]
        rev = (page.get("revisions") or [{}])[0]
        slots = rev.get("slots", {})
        content = slots.get("main", {}).get("content") if slots else None
        return {
            "title": page.get("title", title),
            "pageid": page.get("pageid", 0),
            "ns": page.get("ns", 0),
            "protection": page.get("protection", []),
            "lastrevid": page.get("lastrevid", 0),
            "revision": rev,
            "content": content,
        }

    def get_user_info(self, users: list[str]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        unique = list(dict.fromkeys(u for u in users if u))
        for start in range(0, len(unique), 50):
            chunk = unique[start:start + 50]
            data = self._request(
                {
                    "action": "query",
                    "list": "users",
                    "ususers": "|".join(chunk),
                    "usprop": "blockinfo|editcount|registration|groups",
                }
            )
            for user in data.get("query", {}).get("users", []):
                name = user.get("name", "")
                out[name] = user
        return out

    def read_wikitext(self, title: str) -> str | None:
        page = self.get_page(title)
        return page.get("content") if page else None

    # ------------------------------------------------------------------ write
    def _require_write(self) -> None:
        if not self.allow_writes:
            raise SafetyError("writes are disabled for this client")
        if self.auth.mode == "none":
            raise SafetyError("write requested without authentication")

    def edit(
        self,
        *,
        title: str,
        text: str,
        summary: str,
        baserevid: int | None = None,
        minor: bool = False,
        bot: bool = True,
    ) -> dict:
        self._require_write()
        params: dict[str, Any] = {
            "action": "edit",
            "title": title,
            "text": text,
            "summary": summary,
            "token": self.csrf_token(),
            "watchlist": "nochange",
        }
        if baserevid:
            params["baserevid"] = str(baserevid)
        if minor:
            params["minor"] = "1"
        if bot:
            params["bot"] = "1"
        data = self._request(params, method="POST")
        edit = data.get("edit") or {}
        if edit.get("result") != "Success":
            captcha = edit.get("captcha") or {}
            if captcha:
                raise WikiError(
                    "edit requires CAPTCHA; grant skipcaptcha/bot flag",
                    code="captcha",
                )
            raise WikiError(
                f"edit failed: {edit.get('result') or 'unknown'}", code="edit_failed"
            )
        return data

    def rollback(self, *, title: str, user: str, summary: str) -> dict:
        self._require_write()
        return self._request(
            {
                "action": "rollback",
                "title": title,
                "user": user,
                "summary": summary,
                "token": self.csrf_token(),
                "watchlist": "nochange",
            },
            method="POST",
        )

    def add_talk_section(self, *, user: str, text: str, summary: str) -> dict:
        self._require_write()
        return self._request(
            {
                "action": "edit",
                "title": f"User talk:{user}",
                "section": "new",
                "text": text,
                "summary": summary,
                "token": self.csrf_token(),
                "watchlist": "nochange",
                "bot": "1",
                "notminor": "1",
            },
            method="POST",
        )

    def edit_report_page(self, *, title: str, text: str, summary: str) -> dict:
        self._require_write()
        return self.edit(title=title, text=text, summary=summary, bot=True)


def run_page_disabled(wikitext: str | None) -> bool:
    """ClueBot NG-style emergency shutoff: page content False/0/no/off."""
    if wikitext is None:
        return False
    text = wikitext.strip().casefold()
    if text in {"false", "0", "no", "off", "stop", "disabled"}:
        return True
    # Allow a simple "|run=false" parameter as well.
    return bool(re.search(r"\brun\s*=\s*(false|0|no|off)\b", text))


def bots_template_excluded(wikitext: str | None, bot_name: str) -> bool:
    """Honour {{nobots}} / {{bots|deny=...}} on a page."""
    if not wikitext:
        return False
    for match in _BOTS_RE.finditer(wikitext):
        template = match.group(1).lower()
        args = (match.group(2) or "").strip()
        if template == "nobots":
            return True
        low = args.lower()
        if "deny=all" in low.replace(" ", ""):
            return True
        if "deny=" in low:
            denied = low.split("deny=", 1)[1].split("|", 1)[0]
            if bot_name.lower() in denied:
                return True
        if "allow=" in low:
            allowed = low.split("allow=", 1)[1].split("|", 1)[0]
            if bot_name.lower() not in allowed:
                return True
    return False
