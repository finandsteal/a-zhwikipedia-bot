"""Fast local web UI for manually labelling diffs.

Run:
    python -m tools.annotate --data data/dataset.jsonl --port 8765

Keyboard: 1/A = bad, 2/D = good, S/Space = skip, U = undo, arrows = navigate.
Labels are stored in SQLite and can be exported to JSONL.
"""

from __future__ import annotations

import argparse
import base64
import hmac
import json
import mimetypes
import os
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from vandalbot.annotation import AnnotationStore, load_queue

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

    def payload(self, item: dict) -> dict:
        rid = int(item["revid"])
        row = self.annotations.get(rid) or {}
        return {
            **item,
            "label": row.get("label"),
            "note": row.get("note", ""),
            "updated_at": row.get("updated_at", ""),
        }

    def stats(self) -> dict:
        return self.store.stats(len(self.items))


class Handler(BaseHTTPRequestHandler):
    app: AnnotationApp
    auth: tuple[str, str] | None = None
    server_version = "zhwiki-annotator/0.1"

    def log_message(self, fmt, *args):  # quieter console
        return

    # ---------------------------------------------------------------- helpers
    def _authorized(self) -> bool:
        if not self.auth:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Basic "):
            return False
        try:
            decoded = base64.b64decode(header[6:]).decode("utf-8")
            user, password = decoded.split(":", 1)
        except (ValueError, UnicodeDecodeError):
            return False
        expected_user, expected_password = self.auth
        return hmac.compare_digest(user, expected_user) and hmac.compare_digest(
            password, expected_password
        )

    def _require_auth(self) -> bool:
        if self._authorized():
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="zhwiki annotator"')
        body = b"authentication required"
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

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

    # ------------------------------------------------------------------- HTTP
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path == "/healthz":
            self._send(200, b"ok\n", "text/plain; charset=utf-8")
            return
        if not self._require_auth():
            return
        self.app.reload_if_changed()
        if path in {"/", "/index.html"}:
            self._static("index.html")
            return
        if path.startswith("/static/"):
            self._static(path[len("/static/"):])
            return
        if path == "/api/items":
            kind = (query.get("filter", ["unlabeled"])[0] or "unlabeled").lower()
            if kind not in {"all", "unlabeled", "bad", "good", "skip"}:
                kind = "unlabeled"
            text = query.get("q", [""])[0]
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
                "items": [self.app.payload(item) for item in chunk],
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
        if not self._require_auth():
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
        self.app.store.upsert(revid, label, note=note, source=item.get("source", ""))
        self.app.annotations[revid] = {
            "revid": revid, "label": label, "note": note,
            "source": item.get("source", ""),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._json(200, {"ok": True, "stats": self.app.stats()})

    def do_DELETE(self):
        if not self._require_auth():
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
    parser.add_argument("--auth-user", default=os.environ.get("ANNOTATOR_USER", "annotator"))
    parser.add_argument("--auth-password", default=os.environ.get("ANNOTATOR_PASSWORD", ""))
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
    Handler.auth = (args.auth_user, args.auth_password) if args.auth_password else None
    if args.host not in {"127.0.0.1", "localhost"} and not args.auth_password:
        print("WARNING: public bind without ANNOTATOR_PASSWORD; set one before exposing")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"queue={len(items)} db={args.db}")
    print(f"open {url}")
    print("keys: 1/a=bad  2/d=good  s/space=skip  u=undo  arrows=navigate")
    if Handler.auth:
        print("basic auth enabled")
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
