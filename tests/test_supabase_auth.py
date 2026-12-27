from __future__ import annotations

from typing import Any

import pytest

from db.db_client import (
    AuthenticatedSupabaseRestClient,
    DatabaseError,
    PublicSupabaseRestClient,
    SupabaseRestClient,
)


class FakeResponse:
    def __init__(self, *, ok: bool = True, text: str = "", payload: Any = None) -> None:
        self.ok = ok
        self.text = text
        self.content = b"{}" if ok else text.encode()
        self._payload = payload if payload is not None else {}
        self.status_code = 200 if ok else 403

    def json(self) -> Any:
        return self._payload


class FakeSession:
    def __init__(self, response: FakeResponse | None = None) -> None:
        self.response = response or FakeResponse()
        self.calls: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": method, "url": url, **kwargs})
        return self.response


def request_headers(client: SupabaseRestClient, session: FakeSession) -> dict[str, str]:
    client.select("matches", columns="id")
    return session.calls[-1]["headers"]


def test_legacy_service_role_jwt_is_sent_as_bearer() -> None:
    fake_jwt = "header.payload.signature"
    session = FakeSession()
    headers = request_headers(
        SupabaseRestClient("https://example.supabase.co", fake_jwt, session=session),
        session,
    )
    assert headers["apikey"] == fake_jwt
    assert headers["Authorization"] == f"Bearer {fake_jwt}"


def test_new_service_secret_uses_apikey_without_authorization() -> None:
    fake_secret = "test-service-key"
    session = FakeSession()
    headers = request_headers(
        SupabaseRestClient("https://example.supabase.co", fake_secret, session=session),
        session,
    )
    assert headers["apikey"] == fake_secret
    assert "Authorization" not in headers


@pytest.mark.parametrize(
    ("method", "args", "kwargs"),
    [
        ("insert", ("matches", [{"id": 1}]), {}),
        ("upsert", ("matches", [{"id": 1}]), {}),
        ("update", ("matches", {"status": "finished"}), {"filters": {"id": "eq.1"}}),
        ("delete", ("matches",), {"filters": {"id": "eq.1"}}),
    ],
)
def test_public_client_rejects_all_mutations(
    method: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    client = PublicSupabaseRestClient(
        "https://example.supabase.co", "test-service-key", session=FakeSession()
    )
    with pytest.raises(PermissionError, match="read-only"):
        getattr(client, method)(*args, **kwargs)


def test_authenticated_client_sends_access_token_as_bearer() -> None:
    session = FakeSession()
    client = AuthenticatedSupabaseRestClient(
        "https://example.supabase.co",
        "test-service-key",
        "user-access-token",
        session=session,
    )
    headers = request_headers(client, session)
    assert headers["apikey"] == "test-service-key"
    assert headers["Authorization"] == "Bearer user-access-token"


def test_rpc_uses_postgrest_rpc_endpoint_with_empty_parameters() -> None:
    session = FakeSession(FakeResponse(payload=[]))
    client = SupabaseRestClient(
        "https://example.supabase.co", "test-service-key", session=session
    )

    assert client.rpc("verify_public_table_acl") == []
    assert session.calls[-1]["method"] == "POST"
    assert session.calls[-1]["url"] == (
        "https://example.supabase.co/rest/v1/rpc/verify_public_table_acl"
    )
    assert session.calls[-1]["json"] == {}


def test_rpc_rejects_invalid_function_path() -> None:
    client = SupabaseRestClient(
        "https://example.supabase.co", "test-service-key", session=FakeSession()
    )
    with pytest.raises(ValueError, match="function name"):
        client.rpc("schema/function")


def test_upsert_can_skip_large_representation_response() -> None:
    session = FakeSession(FakeResponse(payload=[]))
    client = SupabaseRestClient(
        "https://example.supabase.co", "test-service-key", session=session
    )

    assert client.upsert(
        "match_analysis_cache",
        [{"match_id": 1, "analysis_json": {"ai_analysis": "sample"}}],
        on_conflict="match_id",
        return_representation=False,
        retry_on_timeout=True,
    ) == []
    assert session.calls[-1]["headers"]["Prefer"] == (
        "resolution=merge-duplicates,return=minimal"
    )


def test_idempotent_upsert_retries_one_transport_timeout() -> None:
    class TimeoutOnceSession(FakeSession):
        def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            self.calls.append({"method": method, "url": url, **kwargs})
            if len(self.calls) == 1:
                import requests

                raise requests.ReadTimeout("timed out")
            return FakeResponse(payload=[])

    session = TimeoutOnceSession()
    client = SupabaseRestClient(
        "https://example.supabase.co", "test-service-key", session=session
    )

    assert client.upsert(
        "match_analysis_cache",
        [{"match_id": 1, "analysis_json": {"ai_analysis": "sample"}}],
        on_conflict="match_id",
        return_representation=False,
        retry_on_timeout=True,
    ) == []
    assert len(session.calls) == 2


def test_database_errors_do_not_expose_body_or_credentials_in_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_jwt = "header.payload.signature"
    response_body = f"provider error contained {fake_jwt}"
    session = FakeSession(FakeResponse(ok=False, text=response_body))
    client = SupabaseRestClient(
        "https://example.supabase.co", fake_jwt, session=session
    )

    with pytest.raises(DatabaseError) as error:
        client.select("matches")

    # No credential or body is included in the exception that a caller may log.
    assert fake_jwt not in str(error.value)
    assert response_body not in str(error.value)
    assert fake_jwt not in caplog.text


def test_rpc_database_error_exposes_only_safe_postgrest_code_and_message() -> None:
    session = FakeSession(
        FakeResponse(
            ok=False,
            text="ignored raw body",
            payload={
                "code": "P0001",
                "message": "AI coupon generation is restricted to authorized users",
                "details": "sensitive row detail",
                "hint": "sensitive SQL hint",
            },
        )
    )
    session.response.status_code = 400
    client = SupabaseRestClient(
        "https://example.supabase.co", "test-service-key", session=session
    )

    with pytest.raises(DatabaseError) as error:
        client.rpc("create_ai_coupon_runs", {})

    assert "P0001" in str(error.value)
    assert "AI coupon generation is restricted to authorized users" in str(error.value)
    assert "sensitive row detail" not in str(error.value)
    assert "sensitive SQL hint" not in str(error.value)


def test_rpc_database_error_hides_credential_like_messages() -> None:
    session = FakeSession(
        FakeResponse(
            ok=False,
            text="ignored raw body",
            payload={
                "code": "P0001",
                "message": "Bearer token: secret-value",
            },
        )
    )
    session.response.status_code = 400
    client = SupabaseRestClient(
        "https://example.supabase.co", "test-service-key", session=session
    )

    with pytest.raises(DatabaseError) as error:
        client.rpc("create_ai_coupon_runs", {})

    assert "P0001" in str(error.value)
    assert "secret-value" not in str(error.value)


def test_successful_supabase_request_logs_duration_without_query_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    session = FakeSession()
    client = SupabaseRestClient(
        "https://example.supabase.co", "test-service-key", session=session
    )

    client.select("matches", filters={"id": "eq.123"})

    assert "Supabase GET matches completed in" in caplog.text
    assert "eq.123" not in caplog.text


def test_migration_ledger_comparison_is_exercised_with_source_checksums() -> None:
    from db.migrations import discover_migrations, verify_ledger

    migrations = discover_migrations()

    class SourceLedger:
        def select_all(self, *_: Any, **__: Any) -> list[dict[str, str]]:
            return [
                {"version": migration.version, "checksum": migration.checksum}
                for migration in migrations
            ]

    assert verify_ledger(migrations, SourceLedger()) == {
        "missing": [],
        "mismatched": [],
        "unknown": [],
    }


def test_auth_session_is_restored_from_refresh_cookie_after_page_reload(monkeypatch) -> None:
    from types import SimpleNamespace

    from app import auth

    session_state: dict[str, Any] = {}
    monkeypatch.setattr(auth.st, "session_state", session_state)
    monkeypatch.setattr(
        auth.st,
        "context",
        SimpleNamespace(cookies={auth.AUTH_REFRESH_COOKIE: "persisted-refresh-token"}),
    )
    refreshed = {
        "access_token": "new-access-token",
        "refresh_token": "rotated-refresh-token",
        "expires_at": 4_000_000_000,
        "user_id": "user-123",
        "email": "user@example.com",
    }
    refresh_calls: list[dict[str, Any]] = []

    def fake_refresh(session: dict[str, Any]) -> dict[str, Any]:
        refresh_calls.append(session)
        return refreshed

    monkeypatch.setattr(auth, "_refresh", fake_refresh)

    assert auth.get_auth_session() == refreshed
    assert refresh_calls == [{"refresh_token": "persisted-refresh-token"}]
    assert session_state[auth.AUTH_SESSION_KEY] == refreshed


def test_auth_session_can_restore_from_component_cookie_when_request_cookie_is_missing(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from app import auth

    session_state: dict[str, Any] = {}
    monkeypatch.setattr(auth.st, "session_state", session_state)
    monkeypatch.setattr(auth.st, "context", SimpleNamespace(cookies={}))
    refreshed = {
        "access_token": "new-access-token",
        "refresh_token": "rotated-refresh-token",
        "expires_at": 4_000_000_000,
        "user_id": "user-123",
        "email": "user@example.com",
    }
    refresh_calls: list[dict[str, Any]] = []

    def fake_refresh(session: dict[str, Any]) -> dict[str, Any]:
        refresh_calls.append(session)
        return refreshed

    monkeypatch.setattr(auth, "_refresh", fake_refresh)

    assert auth.get_auth_session(refresh_token="component-refresh-token") == refreshed
    assert refresh_calls == [{"refresh_token": "component-refresh-token"}]


def test_auth_session_restores_refresh_only_cookie_into_server_session(monkeypatch) -> None:
    from types import SimpleNamespace

    from app import auth

    session_state: dict[str, Any] = {}
    session = {
        "access_token": "valid-access-token",
        "refresh_token": "valid-refresh-token",
        "expires_at": 4_000_000_000,
        "user_id": "user-123",
        "email": "user@example.com",
    }
    monkeypatch.setattr(auth.st, "session_state", session_state)
    monkeypatch.setattr(auth.st, "context", SimpleNamespace(cookies={}))
    refreshed = {
        **session,
        "access_token": "refreshed-access-token",
        "refresh_token": "rotated-refresh-token",
    }
    refresh_calls: list[dict[str, Any]] = []

    def fake_refresh(cookie_session: dict[str, Any]) -> dict[str, Any]:
        refresh_calls.append(cookie_session)
        return refreshed

    monkeypatch.setattr(auth, "_refresh", fake_refresh)

    serialized = auth._serialize_auth_cookie(session)

    assert auth.get_auth_session(refresh_token=serialized) == refreshed
    assert refresh_calls == [
        {"refresh_token": "valid-refresh-token", "user_id": "user-123"}
    ]
    assert session_state[auth.AUTH_SESSION_KEY] == refreshed


def test_auth_cookie_stores_only_refresh_token_and_user_id() -> None:
    import base64
    import json

    from app import auth

    session = {
        "access_token": "secret-access-token",
        "refresh_token": "safe-refresh-token",
        "expires_at": 4_000_000_000,
        "user_id": "user-123",
        "email": "user@example.com",
    }

    cookie = auth._serialize_auth_cookie(session)
    prefix, encoded = cookie.split(".", 1)
    payload = json.loads(
        base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    )

    assert prefix == "v2"
    assert payload == {"refresh_token": "safe-refresh-token", "user_id": "user-123"}
    assert "secret-access-token" not in cookie
    assert auth.AUTH_COOKIE_MAX_AGE_SECONDS == 7 * 24 * 60 * 60


def test_legacy_v1_cookie_restores_refresh_token_only_and_rewrites_as_v2() -> None:
    import base64
    import json

    from app import auth

    legacy_payload = {
        "access_token": "legacy-access-token",
        "refresh_token": "legacy-refresh-token",
        "expires_at": 4_000_000_000,
        "user_id": "legacy-user",
        "email": "legacy@example.com",
    }
    encoded = base64.urlsafe_b64encode(
        json.dumps(legacy_payload, separators=(",", ":")).encode()
    ).decode().rstrip("=")

    restored = auth._session_from_auth_cookie(f"v1.{encoded}")

    assert restored == {
        "refresh_token": "legacy-refresh-token",
        "user_id": "legacy-user",
    }
    rewritten = auth._serialize_auth_cookie(restored)
    assert rewritten.startswith("v2.")
    assert "legacy-access-token" not in rewritten


def test_sign_out_deletes_browser_auth_cookie(monkeypatch) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from app import auth

    class FakeCookieManager:
        def __init__(self, **_kwargs):
            self.deleted: list[str] = []

        def get(self, _name):
            return None

        def delete(self, name):
            self.deleted.append(name)

    manager = FakeCookieManager()
    session_state = {
        auth.AUTH_SESSION_KEY: {
            "access_token": "access",
            "refresh_token": "refresh",
            "expires_at": 4_000_000_000,
        }
    }
    monkeypatch.setattr(auth.st, "session_state", session_state)
    monkeypatch.setattr(auth.st, "context", SimpleNamespace(cookies={}))
    monkeypatch.setattr("extra_streamlit_components.CookieManager", lambda **_kwargs: manager)
    monkeypatch.setattr(auth.st, "sidebar", nullcontext())
    monkeypatch.setattr(auth.st, "container", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(auth.st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(auth.st, "info", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(auth.st, "radio", lambda *_args, **_kwargs: "Giriş")
    monkeypatch.setattr(auth.st, "form", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(auth.st, "text_input", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(auth.st, "form_submit_button", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(auth, "sign_out", lambda _session: None)

    auth._handle_sign_out()
    auth.render_auth_sidebar()

    assert manager.deleted == [auth.AUTH_REFRESH_COOKIE]
    # An initial request cookie survives for the lifetime of the WebSocket.
    auth.st.context.cookies[auth.AUTH_REFRESH_COOKIE] = "stale-request-cookie"
    monkeypatch.setattr(auth, "_refresh", lambda _: pytest.fail("restored after logout"))
    assert auth.get_auth_session() is None
    assert auth.get_auth_session(refresh_token="stale-component-cookie") is None
    auth._store_session({"access_token": "new", "refresh_token": "new", "expires_at": 4_000_000_000})
    assert auth.get_auth_session()["access_token"] == "new"


def test_auth_cookie_rewrite_uses_secure_seven_day_strict_settings(monkeypatch) -> None:
    from contextlib import nullcontext

    from app import auth

    class FakeCookieManager:
        def __init__(self, **_kwargs):
            self.value = "old-v1-cookie"
            self.set_call: tuple[tuple[Any, ...], dict[str, Any]] | None = None

        def get(self, _name):
            return self.value

        def set(self, *args, **kwargs):
            self.set_call = (args, kwargs)

    manager = FakeCookieManager()
    session_state = {
        auth.AUTH_SESSION_KEY: {
            "access_token": "must-not-leak",
            "refresh_token": "refresh-token",
            "expires_at": 4_000_000_000,
            "user_id": "user-123",
            "email": "user@example.com",
        }
    }
    monkeypatch.setattr(auth.st, "session_state", session_state)
    monkeypatch.setattr(auth.st, "context", type("Context", (), {"cookies": {}})())
    monkeypatch.setattr("extra_streamlit_components.CookieManager", lambda **_kwargs: manager)
    monkeypatch.setattr(auth.st, "sidebar", nullcontext())
    monkeypatch.setattr(auth.st, "container", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(auth.st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(auth.st, "caption", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(auth.st, "button", lambda *_args, **_kwargs: None)

    auth.render_auth_sidebar()

    assert manager.set_call is not None
    args, kwargs = manager.set_call
    assert args[0] == auth.AUTH_REFRESH_COOKIE
    assert args[1].startswith("v2.")
    assert "must-not-leak" not in args[1]
    assert kwargs == {
        "path": "/",
        "max_age": 7 * 24 * 60 * 60,
        "secure": True,
        "same_site": "strict",
    }
    # A second tab has rotated the shared cookie. Ordinary reruns in this tab
    # must never write the old refresh credential over the newer one.
    manager.value = "rotated-in-another-tab"
    manager.set_call = None
    auth.render_auth_sidebar()
    assert manager.set_call is None


def test_expiring_tab_waits_for_current_browser_cookie_before_rotation(monkeypatch) -> None:
    from app import auth

    state = {
        auth.AUTH_SIDEBAR_ACTIVE: True,
        auth.AUTH_COOKIE_SYNCED: True,
        auth.AUTH_SESSION_KEY: {"refresh_token": "stale", "expires_at": 1},
    }
    monkeypatch.setattr(auth.st, "session_state", state)
    calls = []

    def refresh(source):
        calls.append(source["refresh_token"])
        return {"refresh_token": "next", "access_token": "valid", "expires_at": 4_000_000_000}

    monkeypatch.setattr(auth, "_refresh", refresh)
    assert auth.get_auth_session(refresh_token="") is None
    assert auth.get_auth_session() is None
    assert not calls
    assert auth.get_auth_session(refresh_token="latest")["access_token"] == "valid"
    assert auth.get_auth_session()["access_token"] == "valid"
    assert calls == ["latest"]
    assert auth.AUTH_COOKIE_SYNCED not in state


@pytest.mark.parametrize("status", [408, 429, 503, None])
def test_temporary_failure_retains_refresh_and_backs_off(monkeypatch, status) -> None:
    from types import SimpleNamespace

    from app import auth

    state = {auth.AUTH_SESSION_KEY: {"expires_at": 1, "refresh_token": "original"}}
    monkeypatch.setattr(auth.st, "session_state", state)
    monkeypatch.setattr(auth, "get_public_supabase_settings", lambda: SimpleNamespace(
        supabase_url="https://example.supabase.co", supabase_anon_key="test",
    ))
    calls = []

    def request(*args, **kwargs):
        calls.append(kwargs["json"]["refresh_token"])
        if len(calls) == 1:
            if status is None:
                raise auth.requests.Timeout()
            response = FakeResponse(ok=False)
            response.status_code = status
            return response
        return FakeResponse(ok=True, payload={
            "access_token": "new", "refresh_token": "rotated", "expires_at": 4_000_000_000,
        })

    monkeypatch.setattr(auth.requests, "request", request)
    assert auth.get_auth_session(refresh_token="original") is None
    assert auth.get_auth_session(refresh_token="original") is None
    assert calls == ["original"]
    assert auth.AUTH_CLEAR_COOKIE_KEY not in state
    assert state[auth.AUTH_SESSION_KEY]["refresh_token"] == "original"
    state[auth.AUTH_RETRY_AT] = 0
    assert auth.get_auth_session(refresh_token="latest")["refresh_token"] == "rotated"
    assert calls == ["original", "latest"]
    assert auth.AUTH_RETRY_AT not in state


@pytest.mark.parametrize(
    "cookie_value",
    [
        "v2.not-valid-json",
        "v1.eyJhY2Nlc3NfdG9rZW4iOiJleHBpcmVkIiwiZXhwaXJlc19hdCI6MSwicmVmcmVzaF90b2tlbiI6ImV4cGlyZWQtcmVmcmVzaCJ9",
    ],
)
def test_malformed_or_expired_auth_cookie_is_cleared(monkeypatch, cookie_value: str) -> None:
    from types import SimpleNamespace

    from app import auth

    session_state: dict[str, Any] = {}
    monkeypatch.setattr(auth.st, "session_state", session_state)
    monkeypatch.setattr(
        auth.st,
        "context",
        SimpleNamespace(cookies={auth.AUTH_REFRESH_COOKIE: cookie_value}),
    )
    refresh_calls: list[dict[str, Any]] = []

    def failed_refresh(session: dict[str, Any]) -> dict[str, Any]:
        refresh_calls.append(session)
        raise auth.AuthError("expired")

    monkeypatch.setattr(auth, "_refresh", failed_refresh)

    assert auth.get_auth_session() is None
    assert session_state[auth.AUTH_CLEAR_COOKIE_KEY] is True
    assert session_state[auth.AUTH_NOTICE_KEY][0] == "warning"
    if cookie_value.startswith("v1."):
        assert refresh_calls == [{"refresh_token": "expired-refresh"}]
    else:
        assert refresh_calls == []


def test_failed_refresh_of_expired_server_session_clears_cookie(monkeypatch) -> None:
    from types import SimpleNamespace

    from app import auth

    session_state = {
        auth.AUTH_SESSION_KEY: {
            "access_token": "expired-access",
            "refresh_token": "expired-refresh",
            "expires_at": 1,
        }
    }
    monkeypatch.setattr(auth.st, "session_state", session_state)
    monkeypatch.setattr(auth.st, "context", SimpleNamespace(cookies={}))
    monkeypatch.setattr(
        auth,
        "_refresh",
        lambda _session: (_ for _ in ()).throw(auth.AuthError("expired")),
    )

    assert auth.get_auth_session() is None
    assert auth.AUTH_CLEAR_COOKIE_KEY in session_state
    assert session_state[auth.AUTH_NOTICE_KEY] == (
        "warning",
        "Oturum süresi doldu. Devam etmek için yeniden giriş yapın.",
    )
