"""Fast local web UI for manually labelling diffs.

Run:
    python -m tools.annotate --data data/dataset.jsonl --port 8765

Keyboard: 1/A = bad, 2/D = good, S/Space = skip, U = undo, arrows = navigate.
Labels are stored in SQLite and can be exported to JSONL.
"""

from __future__ import annotations

import argparse
import hmac
import json
import mimetypes
import os
import secrets
import time
import webbrowser
from datetime import datetime, timezone
from html import escape as html_escape
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from vandalbot.annotation import AnnotationStore, load_queue
from vandalbot.oauth_login import (
    OAuthError,
    OAuthSettings,
    build_authorization_url,
    check_access,
    create_session,
    exchange_code,
    fetch_profile,
    new_pkce_pair,
    sign_session,
    verify_session,
)
from vandalbot.zhconv import convert_text

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "annotator"


class AnnotationApp:
    def __init__(
        self,
        items: list[dict],
        store: AnnotationStore,
        *,
        source: str | Path | None = None,
        limit: int = 0,
        shuffle: bool = False,
        seed: int = 20261114,
    ):
        self.source = Path(source) if source else None
        self.limit = int(limit or 0)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._set_items(items)
        self.store = store
        self.annotations = store.labels()
        self._signature = self._source_signature()

    def _set_items(self, items: list[dict]) -> None:
        self.items = items
        self.by_revid = {int(item["revid"]): item for item in items}

    def _source_signature(self):
        if self.source is None:
            return None
        try:
            stat = self.source.stat()
            return (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return None

    def reload_if_changed(self) -> None:
        """Pick up newly appended daemon review items without restarting."""
        if self.source is None:
            return
        signature = self._source_signature()
        if signature == self._signature:
            return
        try:
            items = load_queue(
                self.source,
                limit=self.limit,
                shuffle=self.shuffle,
                seed=self.seed,
            )
        except OSError:
            items = []
        self._set_items(items)
        self._signature = signature

    def filtered(self, kind: str, query: str) -> list[dict]:
        q = (query or "").strip().casefold()
        out = []
        for item in self.items:
            rid = int(item["revid"])
            label = (self.annotations.get(rid) or {}).get("label")
            if kind == "unlabeled" and label is not None:
                continue
            if kind in {"bad", "good", "skip"} and label != kind:
                continue
            if q and q not in (
                item["title"] + " " + item["user"] + " " + item["comment"]
            ).casefold():
                continue
            out.append(item)
        return out

    def payload(self, item: dict, script: str = "original") -> dict:
        rid = int(item["revid"])
        row = self.annotations.get(rid) or {}
        payload = {
            **item,
            "label": row.get("label"),
            "note": row.get("note", ""),
            "annotator": row.get("annotator", ""),
            "updated_at": row.get("updated_at", ""),
        }
        if script in {"simplified", "traditional"}:
            for key in (
                "title",
                "comment",
                "added",
                "removed",
                "context_old",
                "context_new",
            ):
                value = payload.get(key)
                if isinstance(value, str) and value:
                    payload[key] = convert_text(value, script)
        return payload

    def stats(self) -> dict:
        return self.store.stats(len(self.items))


class Handler(BaseHTTPRequestHandler):
    app: AnnotationApp
    auth_mode: str = "none"
    oauth: OAuthSettings | None = None
    server_version = "zhwiki-annotator/0.1"

    def log_message(self, fmt, *args):  # quieter console
        return

    # ---------------------------------------------------------------- helpers
    def _cookie(self, name: str) -> str | None:
        raw = self.headers.get("Cookie")
        if not raw:
            return None
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except CookieError:
            return None
        morsel = jar.get(name)
        return morsel.value if morsel else None

    def _cookie_headers(
        self, name: str, value: str, max_age: int
    ) -> list[tuple[str, str]]:
        cookie = SimpleCookie()
        cookie[name] = value
        morsel = cookie[name]
        morsel["path"] = "/"
        morsel["max-age"] = str(max(0, int(max_age)))
        morsel["httponly"] = True
        morsel["samesite"] = "Lax"
        if self.oauth is not None and self.oauth.secure_cookies:
            morsel["secure"] = True
        return [("Set-Cookie", morsel.OutputString())]

    def _session(self) -> dict | None:
        if self.auth_mode != "oauth":
            return {"u": "local", "g": [], "exp": 0}
        if self.oauth is None:
            return None
        token = self._cookie("annotator_session")
        if not token:
            return None
        return verify_session(self.oauth.session_secret, token)

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        host = self.headers.get("Host", "")
        return bool(host) and urlparse(origin).netloc == host

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra: dict | list[tuple[str, str]] | None = None,
    ):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        items = extra.items() if isinstance(extra, dict) else (extra or [])
        for key, value in items:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location: str, extra: list[tuple[str, str]] | None = None):
        headers = [("Location", location)]
        if extra:
            headers.extend(extra)
        self._send(302, b"", "text/plain; charset=utf-8", headers)

    def _html_page(
        self,
        status: int,
        title: str,
        body: str,
        extra: list[tuple[str, str]] | None = None,
    ):
        document = f"""<!doctype html>
<html lang="zh-Hant">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:640px;margin:64px auto;padding:0 20px;line-height:1.7;color:#222}}
a{{color:#2563eb}}</style></head>
<body><h1>{html_escape(title)}</h1>{body}</body></html>"""
        self._send(
            status, document.encode("utf-8"), "text/html; charset=utf-8", extra
        )

    def _json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str):
        self._json(status, {"ok": False, "error": message})

    def _static(self, path: str):
        rel = path.lstrip("/") or "index.html"
        target = (STATIC / rel).resolve()
        try:
            target.relative_to(STATIC.resolve())
        except ValueError:
            self._error(403, "forbidden")
            return
        if not target.is_file():
            self._error(404, "not found")
            return
        mime = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self._send(200, target.read_bytes(), mime)

    def _login_page(self):
        groups = (
            html_escape("、".join(self.oauth.allowed_groups))
            if self.oauth is not None
            else "extendedconfirmed、sysop"
        )
        body = (
            f"<p>此工具只開放給 {groups} 群組使用。</p>"
            "<p>請以 MediaWiki 帳號登入；系統會檢查你的使用者群組。</p>"
            '<p><a href="/oauth/start">使用 MediaWiki 帳號登入</a></p>'
        )
        self._html_page(200, "登入 zhwiki 標註工具", body)

    def _serve_index(self, session: dict):
        text = (STATIC / "index.html").read_text(encoding="utf-8")
        user = str(session.get("u") or "")
        groups = [str(group) for group in (session.get("g") or [])]
        label = ""
        if self.auth_mode == "oauth" and user:
            allowed = [
                group
                for group in groups
                if self.oauth is not None and group in self.oauth.allowed_groups
            ]
            label = user + ("（" + "、".join(allowed) + "）" if allowed else "")
        prefix = html_escape(label) + " · " if label else ""
        text = text.replace("<!--USER-->", prefix)
        self._send(200, text.encode("utf-8"), "text/html; charset=utf-8")

    def _oauth_start(self):
        if self.auth_mode != "oauth" or self.oauth is None:
            self._redirect("/")
            return
        state = secrets.token_urlsafe(32)
        verifier, challenge = new_pkce_pair()
        pending = sign_session(
            self.oauth.session_secret,
            {"state": state, "verifier": verifier, "exp": int(time.time()) + 600},
        )
        headers = self._cookie_headers("annotator_oauth", pending, 600)
        self._redirect(build_authorization_url(self.oauth, state, challenge), headers)

    def _oauth_callback(self, query: dict[str, list[str]]):
        if self.auth_mode != "oauth" or self.oauth is None:
            self._redirect("/")
            return
        clear = self._cookie_headers("annotator_oauth", "", 0)
        error = (query.get("error") or [""])[0]
        if error:
            body = (
                f"<p>授權未完成：{html_escape(error)}</p>"
                '<p><a href="/login">返回登入</a></p>'
            )
            self._html_page(403, "登入取消", body, clear)
            return
        code = (query.get("code") or [""])[0]
        state = (query.get("state") or [""])[0]
        token = self._cookie("annotator_oauth")
        pending = (
            verify_session(self.oauth.session_secret, token) if token else None
        )
        if (
            not code
            or not state
            or pending is None
            or not hmac.compare_digest(state, str(pending.get("state", "")))
        ):
            body = (
                "<p>OAuth state 驗證失敗，請重新登入。</p>"
                '<p><a href="/login">返回登入</a></p>'
            )
            self._html_page(400, "登入失敗", body, clear)
            return
        try:
            access_token = exchange_code(
                self.oauth, code, str(pending.get("verifier", ""))
            )
            profile = fetch_profile(self.oauth, access_token)
        except OAuthError as exc:
            body = (
                f"<p>MediaWiki OAuth 驗證失敗：{html_escape(str(exc))}</p>"
                '<p><a href="/login">返回登入</a></p>'
            )
            self._html_page(502, "登入失敗", body, clear)
            return
        username = str(profile.get("username") or "")
        groups = [str(group) for group in (profile.get("groups") or [])]
        reason = check_access(profile, self.oauth.allowed_groups)
        if reason:
            if reason == "blocked":
                detail = "此帳號目前被封鎖，無法使用標註工具。"
            else:
                detail = (
                    f"你的群組（{html_escape('、'.join(groups) or '無')}）不符合要求；"
                    f"需要 {html_escape('、'.join(self.oauth.allowed_groups))}。"
                )
            body = (
                f"<p>使用者：{html_escape(username)}</p><p>{detail}</p>"
                '<p><a href="/logout">登出</a></p>'
            )
            self._html_page(403, "權限不足", body, clear)
            return
        session_token = create_session(
            self.oauth.session_secret,
            username,
            groups,
            ttl=self.oauth.session_ttl,
        )
        headers = self._cookie_headers(
            "annotator_session", session_token, self.oauth.session_ttl
        ) + clear
        self._redirect("/", headers)

    def _logout(self):
        if self.auth_mode != "oauth":
            self._redirect("/")
            return
        headers = (
            self._cookie_headers("annotator_session", "", 0)
            + self._cookie_headers("annotator_oauth", "", 0)
        )
        self._redirect("/login", headers)

    # ------------------------------------------------------------------- HTTP
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path == "/healthz":
            self._send(200, b"ok\n", "text/plain; charset=utf-8")
            return
        if path == "/login":
            if self.auth_mode != "oauth" or self._session():
                self._redirect("/")
            else:
                self._login_page()
            return
        if path == "/oauth/start":
            self._oauth_start()
            return
        if path == "/oauth/callback":
            self._oauth_callback(query)
            return
        if path == "/logout":
            self._logout()
            return
        session = self._session()
        if session is None:
            if path.startswith("/api/"):
                self._error(401, "authentication required")
            else:
                self._redirect("/login")
            return
        self.app.reload_if_changed()
        if path in {"/", "/index.html"}:
            self._serve_index(session)
            return
        if path.startswith("/static/"):
            self._static(path[len("/static/"):])
            return
        if path == "/api/me":
            self._json(200, {
                "ok": True,
                "user": session.get("u", ""),
                "groups": session.get("g", []),
            })
            return
        if path == "/api/items":
            kind = (query.get("filter", ["unlabeled"])[0] or "unlabeled").lower()
            if kind not in {"all", "unlabeled", "bad", "good", "skip"}:
                kind = "unlabeled"
            text = query.get("q", [""])[0]
            script = (query.get("script", ["original"])[0] or "original").lower()
            if script not in {"original", "simplified", "traditional"}:
                script = "original"
            try:
                offset = max(0, int(query.get("offset", ["0"])[0]))
                limit = min(20000, max(1, int(query.get("limit", ["20"])[0])))
            except ValueError:
                self._error(400, "bad offset/limit")
                return
            items = self.app.filtered(kind, text)
            chunk = items[offset:offset + limit]
            self._json(200, {
                "ok": True,
                "total": len(items),
                "offset": offset,
                "limit": limit,
                "items": [self.app.payload(item, script) for item in chunk],
                "stats": self.app.stats(),
            })
            return
        if path == "/api/stats":
            self._json(200, {"ok": True, **self.app.stats()})
            return
        if path == "/api/export":
            lines = []
            for rid, row in sorted(self.app.annotations.items()):
                item = self.app.by_revid.get(int(rid), {})
                lines.append(json.dumps({
                    "revid": int(rid),
                    "label": row["label"],
                    "note": row.get("note", ""),
                    "source": row.get("source", ""),
                    "annotator": row.get("annotator", ""),
                    "title": item.get("title", ""),
                    "user": item.get("user", ""),
                    "timestamp": item.get("timestamp", ""),
                    "updated_at": row.get("updated_at", ""),
                }, ensure_ascii=False))
            body = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
            self._send(200, body, "application/x-ndjson; charset=utf-8", {
                "Content-Disposition": 'attachment; filename="annotations.jsonl"'
            })
            return
        self._error(404, "not found")

    def do_POST(self):
        session = self._session()
        if session is None:
            self._error(401, "authentication required")
            return
        if not self._same_origin():
            self._error(403, "cross-origin request rejected")
            return
        self.app.reload_if_changed()
        parsed = urlparse(self.path)
        if parsed.path != "/api/label":
            self._error(404, "not found")
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 1_000_000:
            self._error(413, "body too large")
            return
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._error(400, "invalid json")
            return
        try:
            revid = int(payload["revid"])
        except (KeyError, TypeError, ValueError):
            self._error(400, "revid required")
            return
        label = str(payload.get("label", "")).lower()
        if label not in {"bad", "good", "skip"}:
            self._error(400, "label must be bad/good/skip")
            return
        item = self.app.by_revid.get(revid)
        if item is None:
            self._error(404, "unknown revid")
            return
        note = str(payload.get("note", ""))[:2000]
        annotator = str(session.get("u") or "")
        self.app.store.upsert(
            revid,
            label,
            note=note,
            source=item.get("source", ""),
            annotator=annotator,
        )
        self.app.annotations[revid] = {
            "revid": revid, "label": label, "note": note,
            "source": item.get("source", ""),
            "annotator": annotator,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._json(200, {"ok": True, "stats": self.app.stats()})

    def do_DELETE(self):
        session = self._session()
        if session is None:
            self._error(401, "authentication required")
            return
        if not self._same_origin():
            self._error(403, "cross-origin request rejected")
            return
        parsed = urlparse(self.path)
        if parsed.path != "/api/label":
            self._error(404, "not found")
            return
        query = parse_qs(parsed.query)
        try:
            revid = int(query.get("revid", [""])[0])
        except ValueError:
            self._error(400, "revid required")
            return
        self.app.store.delete(revid)
        self.app.annotations.pop(revid, None)
        self._json(200, {"ok": True, "stats": self.app.stats()})


def main() -> int:
    parser = argparse.ArgumentParser(description="fast local diff annotation UI")
    parser.add_argument("--data", default="data/dataset.jsonl")
    parser.add_argument("--db", default="data/annotations.sqlite3")
    parser.add_argument("--host", default=os.environ.get("ANNOTATOR_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    parser.add_argument(
        "--auth",
        choices=("none", "oauth"),
        default="none",
        help="none for localhost; oauth for public use",
    )
    parser.add_argument("--limit", type=int, default=0, help="0 = whole file")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--export", metavar="PATH", help="export labels and exit")
    parser.add_argument("--open", action="store_true", help="open browser")
    args = parser.parse_args()

    items = load_queue(args.data, limit=args.limit, shuffle=args.shuffle)
    store = AnnotationStore(args.db)
    if args.export:
        n = store.export(args.export)
        print(f"exported {n} labels -> {args.export}")
        store.close()
        return 0
    if not items:
        print(f"no items yet in {args.data}; waiting for new items")
    app = AnnotationApp(
        items,
        store,
        source=args.data,
        limit=args.limit,
        shuffle=args.shuffle,
    )
    Handler.app = app
    if args.auth == "oauth":
        settings = OAuthSettings.from_env()
        if settings is None:
            print(
                "OAuth settings missing; set ANNOTATOR_OAUTH_CLIENT_ID, "
                "ANNOTATOR_OAUTH_CLIENT_SECRET, and ANNOTATOR_OAUTH_REDIRECT_URI"
            )
            store.close()
            return 2
        Handler.oauth = settings
        Handler.auth_mode = "oauth"
    else:
        if args.host not in {"127.0.0.1", "localhost"}:
            print("refusing to expose the annotator without OAuth; use --auth oauth")
            store.close()
            return 2
        Handler.oauth = None
        Handler.auth_mode = "none"
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"queue={len(items)} db={args.db}")
    print(f"open {url}")
    print("keys: 1/a=bad  2/d=good  s/space=skip  u=undo  arrows=navigate")
    print(f"auth={Handler.auth_mode}")
    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        server.server_close()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
