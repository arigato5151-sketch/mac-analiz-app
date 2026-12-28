from pathlib import Path

import pytest

from app.components import data
from db.db_client import DatabaseError


MIGRATION = Path("db/migrations/056_ai_coupon_authorization_security.sql")
TURKISH_NORMALIZATION_MIGRATION = Path(
    "db/migrations/057_turkish_coupon_market_normalization.sql"
)


def test_coupon_rpc_authorizes_user_and_derives_settlement_and_market_family() -> None:
    sql = MIGRATION.read_text(encoding="utf-8").casefold()

    assert "auth.uid()" in sql
    assert "ai_coupon_generators" in sql
    assert "coupon_market_settlement" in sql
    assert "coupon_market_family" in sql
    assert "pick->>'market_family' <> expected_market_family" in sql
    assert "pick->'settlement' <> expected_settlement" in sql
    assert "from public, anon" in sql
    assert "revoke all on function public.create_ai_coupon_runs" in sql
    assert "grant execute on function public.create_ai_coupon_runs" in sql
    assert "'google gemini: gemini-3.8-flash'" in sql
    assert "'groq: openai/gpt-oss-20b'" in sql
    assert "'nvidia nim: nvidia/nemotron-3-ultra-550b-a55b'" in sql
    assert "where run.generator_user_id = current_user_id" in sql
    assert data.AI_COUPON_ALLOWED_MODELS == {
        "Google Gemini: gemini-3.8-flash",
        "Groq: openai/gpt-oss-20b",
        "NVIDIA NIM: nvidia/nemotron-3.5-lightning-30b-a3b",
    }


def test_coupon_market_normalization_contract_matches_python_and_sql() -> None:
    from app.coupon_results import describe_coupon_market

    sql = TURKISH_NORMALIZATION_MIGRATION.read_text(encoding="utf-8")

    assert "translate(p_value, 'Iİı', 'iii')" in sql
    assert "public.coupon_market_lower(btrim(p_market))" in sql
    assert "public.coupon_market_lower(p_home_name)" in sql
    assert "REVOKE ALL ON FUNCTION public.coupon_market_lower(TEXT)" in sql
    teams = {
        "home_name": "İstanbulspor",
        "away_name": "Iğdır FK",
        "home_team_id": 31,
        "away_team_id": 42,
    }
    assert describe_coupon_market("ISTANBULSPOR 1,5 gol üst", **teams)["side"] == "home"
    assert describe_coupon_market("IĞDIR FK 0,5 gol alt", **teams)["side"] == "away"
    assert describe_coupon_market("Başakşehir 1,5 gol üst", **teams) is None


def test_coupon_release_and_auth_setup_are_documented() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    migration_readme = Path("db/migrations/README.md").read_text(encoding="utf-8")
    required = (
        "056",
        "057",
        "INSERT INTO public.ai_coupon_generators(user_id) VALUES ('<auth.users id>');",
        "Refresh Token Rotation",
    )

    for document in (readme, migration_readme):
        for phrase in required:
            assert phrase in document


def test_coupon_submission_uses_user_token_client(monkeypatch) -> None:
    class FakeDb:
        def select_all(self, table, **_kwargs):
            return [{"id": 1}] if table == "ai_coupon_runs" else []

        def rpc(self, _name, _payload):
            return [{"coupon_id": 1}, {"coupon_id": 2}]

    monkeypatch.setattr(data, "get_authenticated_db", lambda: FakeDb())
    monkeypatch.setattr(
        data,
        "get_db",
        lambda: (_ for _ in ()).throw(AssertionError("public client used for writes")),
    )

    rows = data.submit_ai_coupon_runs(
        request_id="00000000-0000-0000-0000-000000000001",
        session_id="00000000-0000-0000-0000-000000000002",
        coupon_date=__import__("datetime").date(2026, 12, 11),
        ai_model="Google Gemini: gemini-3.8-flash",
        coupons=[],
    )

    assert len(rows) == 2


def test_coupon_submission_rejects_ai_model_outside_rpc_allowlist(monkeypatch) -> None:
    class FakeDb:
        def select_all(self, *_args, **_kwargs):
            return []

        def rpc(self, *_args, **_kwargs):
            raise AssertionError("invalid model must be rejected before RPC")

    monkeypatch.setattr(data, "get_authenticated_db", lambda: FakeDb())

    with pytest.raises(DatabaseError, match="AI modeli veritabanındaki izinli listede değil") as error:
        data.submit_ai_coupon_runs(
            request_id="00000000-0000-0000-0000-000000000001",
            session_id="00000000-0000-0000-0000-000000000002",
            coupon_date=__import__("datetime").date(2026, 12, 12),
            ai_model="Groq: llama-3.3-70b-versatile",
            coupons=[],
        )

    assert "Groq: llama-3.3-70b-versatile" in str(error.value)


def test_coupon_provider_models_match_rpc_allowlist() -> None:
    from app.main import _coupon_ai_models

    models = _coupon_ai_models()

    assert {
        f"{provider}: {model}" for provider, model in models.items()
    } == data.AI_COUPON_ALLOWED_MODELS


def test_coupon_generator_authorization_uses_supported_limited_select(monkeypatch) -> None:
    calls = []
    user_id = "00000000-0000-0000-0000-000000000123"

    class FakeDb:
        def select_all(
            self, table, *, columns="*", filters=None, order=None, page_size=1_000
        ):
            calls.append(("select_all", table, columns, filters, order, page_size))
            return [{"user_id": user_id}]

        def select(
            self, table, *, columns="*", filters=None, limit=None, offset=None, order=None
        ):
            calls.append(("select", table, columns, filters, limit, offset, order))
            return [{"user_id": user_id}]

    monkeypatch.setattr(data, "get_auth_session", lambda: {"user_id": user_id})
    monkeypatch.setattr(data, "get_authenticated_db", FakeDb)

    assert data.is_coupon_generator_authorized()
    assert calls == [
        (
            "select",
            "ai_coupon_generators",
            "user_id",
            {"user_id": f"eq.{user_id}"},
            1,
            None,
            None,
        )
    ]


def test_coupon_reason_is_rendered_as_plain_text(monkeypatch) -> None:
    from app import main

    rendered = []
    monkeypatch.setattr(main.st, "text", lambda value: rendered.append(value))

    main._render_coupon_reason("[link](https://example.invalid) **bold**")

    assert rendered == ["[link](https://example.invalid) **bold**"]
