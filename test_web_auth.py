"""End-to-end tests for the web server's OAuth layer.

Simulates what Claude.ai does — dynamic client registration, authorization
code + PKCE exchange, refresh — including a server restart in between, which
is what used to sign users out. Google is mocked; no network needed.

Run:  python test_web_auth.py      (or: pytest test_web_auth.py)
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from datetime import datetime, timedelta
from unittest import mock

os.environ.setdefault("GOOGLE_ADS_CLIENT_ID", "test-client-id.apps.googleusercontent.com")
os.environ.setdefault("GOOGLE_ADS_CLIENT_SECRET", "test-google-client-secret")
os.environ.setdefault("GOOGLE_ADS_DEVELOPER_TOKEN", "test-dev-token")
os.environ.setdefault("BASE_URL", "https://ads-mcp.example.com")
os.environ.pop("SECRET_KEY", None)  # exercise the derived-key path

from google.auth.exceptions import RefreshError  # noqa: E402
from google.oauth2.credentials import Credentials  # noqa: E402
from mcp.server.auth.provider import AuthorizationCode  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

import web_server  # noqa: E402

REDIRECT = "https://claude.ai/api/mcp/auth_callback"
MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
INIT = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2025-03-26", "capabilities": {},
               "clientInfo": {"name": "test", "version": "1"}},
}
GOOGLE_CREDS = {
    "token": "ya29.google-access",
    "refresh_token": "1//google-refresh",
    "token_uri": "https://oauth2.googleapis.com/token",
    "scopes": web_server._SCOPES,
    "expiry": int(time.time()) + 3600,
}


def _fake_google_refresh(self, _request):
    self.token = "ya29.refreshed-" + secrets.token_hex(4)
    self.expiry = datetime.utcnow() + timedelta(hours=1)


def _register(client, auth_method="none"):
    r = client.post("/register", json={
        "redirect_uris": [REDIRECT],
        "grant_types": ["authorization_code"],
        "token_endpoint_auth_method": auth_method,
    })
    assert r.status_code == 201, r.text
    return r.json()


def _login(app, client, reg):
    """Stand in for the Google round trip: mint an auth code the way
    /auth/callback does, then exchange it at /token with PKCE."""
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    provider = app.state.provider
    code = secrets.token_urlsafe(32)
    provider._auth_codes[code] = AuthorizationCode(
        code=code, scopes=web_server._SCOPES, expires_at=time.time() + 600,
        client_id=reg["client_id"], code_challenge=challenge,
        redirect_uri=REDIRECT, redirect_uri_provided_explicitly=True,
    )
    provider._auth_code_creds[code] = {"credentials": dict(GOOGLE_CREDS), "email": "user@example.com"}
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": REDIRECT,
            "client_id": reg["client_id"], "code_verifier": verifier}
    if reg.get("client_secret"):
        form["client_secret"] = reg["client_secret"]
    r = client.post("/token", data=form)
    assert r.status_code == 200, r.text
    return r.json()


def _refresh(client, reg, refresh_token):
    form = {"grant_type": "refresh_token", "refresh_token": refresh_token, "client_id": reg["client_id"]}
    if reg.get("client_secret"):
        form["client_secret"] = reg["client_secret"]
    return client.post("/token", data=form)


def _mcp_status(client, access_token):
    r = client.post("/mcp", json=INIT, headers={**MCP_HEADERS, "Authorization": f"Bearer {access_token}"})
    return r.status_code


def test_token_response_includes_refresh_token():
    app = web_server.create_app()
    with TestClient(app) as c:
        tokens = _login(app, c, _register(c))
        assert tokens.get("refresh_token"), "no refresh token issued — Claude can't stay signed in"
        assert _mcp_status(c, tokens["access_token"]) == 200


def test_survives_restart_and_refreshes():
    """The bug: after a restart the client and tokens were forgotten."""
    app1 = web_server.create_app()
    with TestClient(app1) as c1:
        reg = _register(c1)
        tokens = _login(app1, c1, reg)

    app2 = web_server.create_app()  # simulated Railway redeploy
    with TestClient(app2) as c2, mock.patch.object(Credentials, "refresh", _fake_google_refresh):
        assert _mcp_status(c2, tokens["access_token"]) == 200, "access token lost on restart"
        r = _refresh(c2, reg, tokens["refresh_token"])
        assert r.status_code == 200, f"refresh after restart failed: {r.text}"
        new = r.json()
        assert new["refresh_token"] and new["access_token"] != tokens["access_token"]
        assert _mcp_status(c2, new["access_token"]) == 200
        # refreshed bearer carries the refreshed Google token
        payload = app2.state.provider.decode_token_payload(new["access_token"])
        assert payload["credentials"]["token"].startswith("ya29.refreshed-")
        # and the rotated refresh token keeps working
        assert _refresh(c2, reg, new["refresh_token"]).status_code == 200


def test_authorize_accepts_client_registered_before_restart():
    with TestClient(web_server.create_app()) as c1:
        reg = _register(c1)
    with TestClient(web_server.create_app(), follow_redirects=False) as c2:
        r = c2.get("/authorize", params={
            "response_type": "code", "client_id": reg["client_id"], "redirect_uri": REDIRECT,
            "code_challenge": "x" * 43, "code_challenge_method": "S256", "state": "s",
        })
        assert r.status_code == 302, r.text
        assert r.headers["location"].startswith("https://accounts.google.com/"), r.headers["location"]


def test_confidential_client_survives_restart():
    app1 = web_server.create_app()
    with TestClient(app1) as c1:
        reg = _register(c1, auth_method="client_secret_post")
        assert reg["client_secret"]
        tokens = _login(app1, c1, reg)
    with TestClient(web_server.create_app()) as c2, \
            mock.patch.object(Credentials, "refresh", _fake_google_refresh):
        assert _refresh(c2, reg, tokens["refresh_token"]).status_code == 200
        bad = {**reg, "client_secret": "wrong"}
        assert _refresh(c2, bad, tokens["refresh_token"]).status_code == 401


def test_revoked_google_grant_returns_invalid_grant():
    app = web_server.create_app()

    def revoked(self, _req):
        raise RefreshError("invalid_grant: Token has been expired or revoked.")

    with TestClient(app) as c:
        reg = _register(c)
        tokens = _login(app, c, reg)
        with mock.patch.object(Credentials, "refresh", revoked):
            r = _refresh(c, reg, tokens["refresh_token"])
        assert r.status_code == 400 and r.json()["error"] == "invalid_grant"


def test_transient_google_error_does_not_sign_out():
    app = web_server.create_app()

    def flaky(self, _req):
        raise ConnectionError("network blip")

    with TestClient(app) as c:
        reg = _register(c)
        tokens = _login(app, c, reg)
        with mock.patch.object(Credentials, "refresh", flaky):
            r = _refresh(c, reg, tokens["refresh_token"])
        assert r.status_code == 200, r.text


def test_token_types_are_not_interchangeable():
    app = web_server.create_app()
    with TestClient(app) as c:
        reg = _register(c)
        tokens = _login(app, c, reg)
        assert _mcp_status(c, tokens["refresh_token"]) == 401
        assert _refresh(c, reg, tokens["access_token"]).status_code == 400
        assert _mcp_status(c, tokens["access_token"][:-4] + "AAAA") == 401


def test_refresh_token_bound_to_client():
    app = web_server.create_app()
    with TestClient(app) as c:
        tokens = _login(app, c, _register(c))
        other = _register(c)
        assert _refresh(c, other, tokens["refresh_token"]).status_code == 400


def test_tampered_client_id_rejected():
    app = web_server.create_app()
    with TestClient(app) as c:
        reg = _register(c)
        tampered = {**reg, "client_id": reg["client_id"][:-3] + "abc"}
        r = c.post("/token", data={"grant_type": "refresh_token", "refresh_token": "x",
                                   "client_id": tampered["client_id"]})
        assert r.status_code == 401


def test_tokens_are_encrypted():
    app = web_server.create_app()
    with TestClient(app) as c:
        tokens = _login(app, c, _register(c))
    for t in (tokens["access_token"], tokens["refresh_token"]):
        assert "google-refresh" not in t
        for chunk in t.split("."):
            try:
                assert b"google-refresh" not in base64.urlsafe_b64decode(chunk + "==")
            except ValueError:
                pass


def test_legacy_access_token_still_accepted():
    """Tokens minted by the previous build must keep working until expiry."""
    app = web_server.create_app()
    secret = web_server._resolve_secret_key()
    payload = {"credentials": {**GOOGLE_CREDS, "client_id": "x", "client_secret": "y"},
               "email": "u@example.com", "client_id": "legacy", "scopes": web_server._SCOPES,
               "expires_at": int(time.time()) + 3600}
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    legacy = f"{body}.{hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()}"
    with TestClient(app) as c:
        assert _mcp_status(c, legacy) == 200


def test_google_access_token_expiry_triggers_refresh():
    """Before: expiry was never stored, so creds looked valid forever."""
    expired = web_server._creds_from_store({**GOOGLE_CREDS, "expiry": int(time.time()) - 60})
    assert not expired.valid
    legacy = web_server._creds_from_store({k: v for k, v in GOOGLE_CREDS.items() if k != "expiry"})
    assert not legacy.valid
    fresh = web_server._creds_from_store(GOOGLE_CREDS)
    assert fresh.valid
    assert fresh.client_secret == os.environ["GOOGLE_ADS_CLIENT_SECRET"]


def test_secret_key_is_stable_without_env():
    assert web_server._resolve_secret_key() == web_server._resolve_secret_key()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
