from __future__ import annotations

import json
import http.client
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from unittest.mock import Mock, patch

from tools.annotate import AnnotationApp, Handler
from vandalbot.annotation import AnnotationStore
from vandalbot.oauth_login import (
    OAuthError,
    OAuthSettings,
    build_authorization_url,
    check_access,
    create_session,
    exchange_code,
    fetch_profile,
    new_pkce_pair,
    verify_session,
)


def make_settings() -> OAuthSettings:
    return OAuthSettings(
        client_id="client",
        client_secret="secret",
        redirect_uri="https://example.toolforge.org/oauth/callback",
        allowed_groups=("extendedconfirmed", "sysop"),
    )


class OAuthHelperTests(unittest.TestCase):
    def test_pkce_and_authorization_url(self) -> None:
        settings = make_settings()
        verifier, challenge = new_pkce_pair()
        self.assertGreaterEqual(len(verifier), 43)
        self.assertNotEqual(verifier, challenge)
        url = build_authorization_url(settings, "state-token", challenge)
        self.assertIn("response_type=code", url)
        self.assertIn("client_id=client", url)
        self.assertIn("code_challenge_method=S256", url)
        self.assertIn("state=state-token", url)
        self.assertIn("redirect_uri=https%3A%2F%2Fexample.toolforge.org", url)

    def test_session_roundtrip_and_tamper(self) -> None:
        settings = make_settings()
        token = create_session(
            settings.session_secret,
            "TestUser",
            ["extendedconfirmed"],
            ttl=3600,
            now=1000,
        )
        payload = verify_session(settings.session_secret, token, now=1001)
        self.assertEqual(payload["u"], "TestUser")
        self.assertEqual(payload["g"], ["extendedconfirmed"])
        self.assertIsNone(verify_session(settings.session_secret, token, now=5000))
        self.assertIsNone(verify_session(settings.session_secret, token + "x", now=1001))
        self.assertIsNone(verify_session(b"wrong-secret", token, now=1001))

    def test_group_and_block_check(self) -> None:
        allowed = ("extendedconfirmed", "sysop")
        self.assertIsNone(check_access({"groups": ["extendedconfirmed"]}, allowed))
        self.assertIsNone(check_access({"groups": ["sysop"]}, allowed))
        self.assertEqual(check_access({"groups": ["user"]}, allowed), "group")
        self.assertEqual(
            check_access(
                {"groups": ["extendedconfirmed"], "blocked": True}, allowed
            ),
            "blocked",
        )

    def test_settings_from_env(self) -> None:
        settings = OAuthSettings.from_env(
            {
                "ANNOTATOR_OAUTH_CLIENT_ID": "id",
                "ANNOTATOR_OAUTH_CLIENT_SECRET": "secret",
                "ANNOTATOR_OAUTH_REDIRECT_URI": "http://127.0.0.1:8765/oauth/callback",
            }
        )
        self.assertIsNotNone(settings)
        assert settings is not None
        self.assertFalse(settings.secure_cookies)
        self.assertEqual(settings.allowed_groups, ("extendedconfirmed", "sysop"))
        self.assertTrue(settings.session_secret)

    def test_token_and_profile_requests(self) -> None:
        settings = make_settings()
        token_response = Mock(status_code=200)
        token_response.json.return_value = {"access_token": "token"}
        profile_response = Mock(status_code=200)
        profile_response.json.return_value = {
            "username": "TestUser",
            "groups": ["extendedconfirmed"],
        }
        with patch(
            "vandalbot.oauth_login.requests.post", return_value=token_response
        ) as post:
            self.assertEqual(
                exchange_code(settings, "code", "verifier"), "token"
            )
            self.assertEqual(post.call_args.kwargs["data"]["client_id"], "client")
        with patch(
            "vandalbot.oauth_login.requests.get", return_value=profile_response
        ):
            profile = fetch_profile(settings, "token")
        self.assertEqual(profile["username"], "TestUser")

    def test_token_failure_raises(self) -> None:
        settings = make_settings()
        response = Mock(status_code=400)
        with patch("vandalbot.oauth_login.requests.post", return_value=response):
            with self.assertRaises(OAuthError):
                exchange_code(settings, "code", "verifier")


class AnnotationAttributionTests(unittest.TestCase):
    def test_store_records_annotator_and_migrates_old_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "labels.sqlite3"
            conn = sqlite3.connect(db)
            conn.execute(
                "CREATE TABLE labels (revid INTEGER PRIMARY KEY, label TEXT NOT NULL, "
                "note TEXT DEFAULT '', source TEXT DEFAULT '', updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO labels(revid,label,updated_at) VALUES(1,'bad','2026-01-01')"
            )
            conn.commit()
            conn.close()
            store = AnnotationStore(db)
            store.upsert(2, "good", annotator="溿")
            labels = store.labels()
            self.assertEqual(labels[1]["annotator"], "")
            self.assertEqual(labels[2]["annotator"], "溿")
            out = Path(tmp) / "out.jsonl"
            store.export(out)
            rows = {
                row["revid"]: row
                for row in (
                    json.loads(line)
                    for line in out.read_text(encoding="utf-8").splitlines()
                )
            }
            self.assertEqual(rows[2]["annotator"], "溿")
            store.close()


class AnnotatorAuthServerTests(unittest.TestCase):
    def test_requires_session_and_records_annotator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AnnotationStore(Path(tmp) / "labels.sqlite3")
            items = [
                {
                    "revid": 1,
                    "title": "Test",
                    "user": "u",
                    "comment": "",
                    "added": "a",
                    "removed": "b",
                    "source": "test",
                }
            ]
            app = AnnotationApp(items, store)
            settings = make_settings()

            class TestHandler(Handler):
                pass

            TestHandler.app = app
            TestHandler.auth_mode = "oauth"
            TestHandler.oauth = settings
            server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(base + "/api/items", timeout=5)
                self.assertEqual(ctx.exception.code, 401)
                ctx.exception.close()

                token = create_session(
                    settings.session_secret,
                    "TestUser",
                    ["extendedconfirmed"],
                )
                body = json.dumps({"revid": 1, "label": "bad", "note": ""}).encode()
                request = urllib.request.Request(
                    base + "/api/label",
                    data=body,
                    method="POST",
                    headers={
                        "Content-Type": "application/json",
                        "Cookie": f"annotator_session={token}",
                    },
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    self.assertEqual(response.status, 200)
                self.assertEqual(store.labels()[1]["annotator"], "TestUser")

                cross_origin = urllib.request.Request(
                    base + "/api/label",
                    data=body,
                    method="POST",
                    headers={
                        "Content-Type": "application/json",
                        "Cookie": f"annotator_session={token}",
                        "Origin": "https://evil.example",
                    },
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    urllib.request.urlopen(cross_origin, timeout=5)
                self.assertEqual(ctx2.exception.code, 403)
                ctx2.exception.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
                store.close()

    def test_oauth_callback_sets_session_with_username(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AnnotationStore(Path(tmp) / "labels.sqlite3")
            app = AnnotationApp([], store)
            settings = OAuthSettings(
                client_id="client",
                client_secret="secret",
                redirect_uri="http://127.0.0.1/oauth/callback",
                allowed_groups=("extendedconfirmed", "sysop"),
            )

            class TestHandler(Handler):
                pass

            TestHandler.app = app
            TestHandler.auth_mode = "oauth"
            TestHandler.oauth = settings
            server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            connection = http.client.HTTPConnection(
                "127.0.0.1", server.server_port, timeout=5
            )
            try:
                connection.request("GET", "/oauth/start")
                start = connection.getresponse()
                start.read()
                self.assertEqual(start.status, 302)
                location = start.getheader("Location", "")
                state = parse_qs(urlparse(location).query)["state"][0]
                pending_cookie = start.getheader("Set-Cookie", "").split(";", 1)[0]

                with patch(
                    "tools.annotate.exchange_code", return_value="access-token"
                ), patch(
                    "tools.annotate.fetch_profile",
                    return_value={
                        "username": "TestUser",
                        "groups": ["extendedconfirmed"],
                    },
                ):
                    connection.request(
                        "GET",
                        f"/oauth/callback?code=abc&state={state}",
                        headers={"Cookie": pending_cookie},
                    )
                    callback = connection.getresponse()
                    callback.read()
                self.assertEqual(callback.status, 302)
                self.assertEqual(callback.getheader("Location"), "/")
                session_cookie = callback.getheader("Set-Cookie", "").split(";", 1)[0]
                self.assertTrue(session_cookie.startswith("annotator_session="))

                connection.request(
                    "GET", "/", headers={"Cookie": session_cookie}
                )
                index_response = connection.getresponse()
                body = index_response.read().decode("utf-8")
                self.assertEqual(index_response.status, 200)
                self.assertIn("TestUser", body)
                self.assertIn("extendedconfirmed", body)
                self.assertIn('id="theme"', body)
                self.assertIn("annotator-theme", body)
            finally:
                connection.close()
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
                store.close()


if __name__ == "__main__":
    unittest.main()
