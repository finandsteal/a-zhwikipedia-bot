"""MediaWiki OAuth 2.0 login helpers for the annotator web UI."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import requests

DEFAULT_AUTHORIZE_URL = "https://zh.wikipedia.org/w/rest.php/oauth2/authorize"
DEFAULT_TOKEN_URL = "https://zh.wikipedia.org/w/rest.php/oauth2/access_token"
DEFAULT_PROFILE_URL = "https://zh.wikipedia.org/w/rest.php/oauth2/resource/profile"
DEFAULT_ALLOWED_GROUPS = ("extendedconfirmed", "sysop")
DEFAULT_SESSION_TTL = 12 * 60 * 60
DEFAULT_USER_AGENT = "zhwiki-vandal-bot-annotator/1.0"


class OAuthError(Exception):
    """Raised when an OAuth exchange or profile request fails."""


@dataclass(frozen=True)
class OAuthSettings:
    client_id: str
    client_secret: str
    redirect_uri: str
    authorize_url: str = DEFAULT_AUTHORIZE_URL
    token_url: str = DEFAULT_TOKEN_URL
    profile_url: str = DEFAULT_PROFILE_URL
    allowed_groups: tuple[str, ...] = DEFAULT_ALLOWED_GROUPS
    session_secret: bytes = b""
    session_ttl: int = DEFAULT_SESSION_TTL
    timeout: float = 20.0
    user_agent: str = DEFAULT_USER_AGENT
    secure_cookies: bool = True

    def __post_init__(self) -> None:
        if not self.session_secret:
            object.__setattr__(
                self,
                "session_secret",
                hmac.new(
                    self.client_secret.encode("utf-8"),
                    b"zhwiki-annotator-session-v1",
                    hashlib.sha256,
                ).digest(),
            )

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> "OAuthSettings | None":
        env = os.environ if environ is None else environ
        client_id = env.get("ANNOTATOR_OAUTH_CLIENT_ID", "").strip()
        client_secret = env.get("ANNOTATOR_OAUTH_CLIENT_SECRET", "").strip()
        redirect_uri = env.get("ANNOTATOR_OAUTH_REDIRECT_URI", "").strip()
        if not (client_id and client_secret and redirect_uri):
            return None
        groups = tuple(
            item.strip()
            for item in env.get(
                "ANNOTATOR_ALLOWED_GROUPS", "extendedconfirmed,sysop"
            ).split(",")
            if item.strip()
        )
        try:
            ttl = int(env.get("ANNOTATOR_SESSION_TTL", str(DEFAULT_SESSION_TTL)))
        except ValueError:
            ttl = DEFAULT_SESSION_TTL
        return cls(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri,
            authorize_url=env.get(
                "ANNOTATOR_OAUTH_AUTHORIZE_URL", DEFAULT_AUTHORIZE_URL
            ),
            token_url=env.get("ANNOTATOR_OAUTH_TOKEN_URL", DEFAULT_TOKEN_URL),
            profile_url=env.get("ANNOTATOR_OAUTH_PROFILE_URL", DEFAULT_PROFILE_URL),
            allowed_groups=groups or DEFAULT_ALLOWED_GROUPS,
            session_secret=env.get("ANNOTATOR_SESSION_SECRET", "").strip().encode("utf-8"),
            session_ttl=ttl,
            secure_cookies=redirect_uri.startswith("https://"),
        )


def new_pkce_pair() -> tuple[str, str]:
    """Return a PKCE (verifier, S256 challenge) pair."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_authorization_url(
    settings: OAuthSettings, state: str, code_challenge: str
) -> str:
    params = {
        "response_type": "code",
        "client_id": settings.client_id,
        "redirect_uri": settings.redirect_uri,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    separator = "&" if "?" in settings.authorize_url else "?"
    return settings.authorize_url + separator + urlencode(params)


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def sign_session(secret: bytes, payload: Mapping[str, Any]) -> str:
    raw = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    signature = hmac.new(secret, raw, hashlib.sha256).digest()
    return f"{_b64encode(raw)}.{_b64encode(signature)}"


def verify_session(
    secret: bytes, token: str, *, now: float | None = None
) -> dict[str, Any] | None:
    try:
        payload_part, signature_part = token.split(".", 1)
        raw = _b64decode(payload_part)
        signature = _b64decode(signature_part)
    except (ValueError, TypeError):
        return None
    expected = hmac.new(secret, raw, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    current = time.time() if now is None else now
    try:
        expires = int(payload.get("exp", 0))
    except (TypeError, ValueError):
        return None
    if expires <= current:
        return None
    return payload


def create_session(
    secret: bytes,
    username: str,
    groups: list[str] | tuple[str, ...],
    *,
    ttl: int = DEFAULT_SESSION_TTL,
    now: float | None = None,
) -> str:
    issued = int(time.time() if now is None else now)
    return sign_session(
        secret,
        {
            "u": username,
            "g": [str(group) for group in groups],
            "iat": issued,
            "exp": issued + int(ttl),
        },
    )


def check_access(
    profile: Mapping[str, Any], allowed_groups: tuple[str, ...]
) -> str | None:
    """Return ``blocked``/``group`` when access should be denied, else None."""
    if profile.get("blocked"):
        return "blocked"
    groups = {str(group) for group in (profile.get("groups") or [])}
    if groups.isdisjoint(allowed_groups):
        return "group"
    return None


def exchange_code(
    settings: OAuthSettings, code: str, code_verifier: str
) -> str:
    payload = {
        "grant_type": "authorization_code",
        "code": code,
        "client_id": settings.client_id,
        "client_secret": settings.client_secret,
        "redirect_uri": settings.redirect_uri,
        "code_verifier": code_verifier,
        "code_challenge_method": "S256",
    }
    try:
        response = requests.post(
            settings.token_url,
            data=payload,
            headers={
                "Accept": "application/json",
                "User-Agent": settings.user_agent,
            },
            timeout=settings.timeout,
        )
    except requests.RequestException as exc:
        raise OAuthError("token request failed") from exc
    if response.status_code != 200:
        raise OAuthError(f"token endpoint returned HTTP {response.status_code}")
    try:
        data = response.json()
    except ValueError as exc:
        raise OAuthError("token endpoint returned non-JSON") from exc
    token = data.get("access_token") if isinstance(data, dict) else None
    if not isinstance(token, str) or not token:
        reason = data.get("error") if isinstance(data, dict) else "missing access_token"
        raise OAuthError(f"token endpoint error: {reason}")
    return token


def fetch_profile(settings: OAuthSettings, access_token: str) -> dict[str, Any]:
    try:
        response = requests.get(
            settings.profile_url,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/json",
                "User-Agent": settings.user_agent,
            },
            timeout=settings.timeout,
        )
    except requests.RequestException as exc:
        raise OAuthError("profile request failed") from exc
    if response.status_code != 200:
        raise OAuthError(f"profile endpoint returned HTTP {response.status_code}")
    try:
        profile = response.json()
    except ValueError as exc:
        raise OAuthError("profile endpoint returned non-JSON") from exc
    if not isinstance(profile, dict) or not profile.get("username"):
        raise OAuthError("profile endpoint returned no username")
    return profile
