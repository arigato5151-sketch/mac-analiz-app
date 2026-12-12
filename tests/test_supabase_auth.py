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


def test_auth_session_reuses_valid_session_cookie_without_rotating_refresh_token(
    monkeypatch,
) -> None:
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
    monkeypatch.setattr(
        auth,
        "_refresh",
        lambda _: pytest.fail("Geçerli oturum çerezi gereksiz yere döndürülmemeli."),
    )

    serialized = auth._serialize_auth_cookie(session)

    assert auth.get_auth_session(refresh_token=serialized) == session
    assert session_state[auth.AUTH_SESSION_KEY] == session
