"""Read-only data access for the match statistics screen."""

from __future__ import annotations

import logging
from time import perf_counter
from datetime import date, datetime, time, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

from config.nvidia import NVIDIA_MODEL
from config.settings import get_public_supabase_settings
from app.auth import get_auth_session
from db.db_client import (
    AuthenticatedSupabaseRestClient,
    DatabaseError,
    PublicSupabaseRestClient,
)

LOG = logging.getLogger(__name__)

AI_COUPON_ALLOWED_MODELS = frozenset(
    {
        "Google Gemini: gemini-3.8-flash",
        "Groq: openai/gpt-oss-20b",
        f"NVIDIA NIM: {NVIDIA_MODEL}",
    }
)


@st.cache_resource(show_spinner=False)
def get_db() -> PublicSupabaseRestClient:
    """Create a cached client that cannot write to Supabase."""
    settings = get_public_supabase_settings()
    return PublicSupabaseRestClient(
        settings.supabase_url,
        settings.supabase_anon_key,
        timeout=min(settings.request_timeout_seconds, 10.0),
        retry_total=1,
    )


def get_authenticated_db() -> AuthenticatedSupabaseRestClient:
    """Create an uncached user-token client so Supabase RLS applies per user."""
    session = get_auth_session()
    if session is None:
        raise PermissionError("Giriş yapmanız gerekiyor.")
    settings = get_public_supabase_settings()
    return AuthenticatedSupabaseRestClient(
        settings.supabase_url,
        settings.supabase_anon_key,
        str(session["access_token"]),
        timeout=min(settings.request_timeout_seconds, 10.0),
        retry_total=1,
    )


def is_coupon_generator_authorized() -> bool:
    """Check the signed-in user against the server-managed allowlist."""
    session = get_auth_session()
    user_id = str(session.get("user_id") or "") if session else ""
    if not user_id:
        return False
    rows = get_authenticated_db().select(
        "ai_coupon_generators",
        columns="user_id",
        filters={"user_id": f"eq.{user_id}"},
        limit=1,
    )
    return bool(rows)


def submit_ai_analysis_feedback(
    *,
    match_id: int,
    model_version: str,
    analysis_hash: str,
    session_id: str,
    helpful: bool,
    issue_codes: list[str],
) -> None:
    """Submit a minimal anonymous rating through the public insert-only API."""
    settings = get_public_supabase_settings()
    headers = {
        "apikey": settings.supabase_anon_key,
        "Content-Type": "application/json",
        "Prefer": "resolution=ignore-duplicates,return=minimal",
    }
    if settings.supabase_anon_key.count(".") == 2:
        headers["Authorization"] = f"Bearer {settings.supabase_anon_key}"
    try:
        response = requests.post(
            f"{settings.supabase_url}/rest/v1/ai_analysis_feedback",
            params={
                "on_conflict": "match_id,model_version,analysis_hash,session_id"
            },
            headers=headers,
            json={
                "match_id": int(match_id),
                "model_version": model_version,
                "analysis_hash": analysis_hash,
                "session_id": session_id,
                "helpful": bool(helpful),
                "issue_codes": issue_codes,
            },
            timeout=settings.request_timeout_seconds,
        )
    except requests.RequestException as exc:
        raise DatabaseError("AI yorum geri bildirimi gönderilemedi.") from exc
    if not response.ok:
        raise DatabaseError(
            f"AI yorum geri bildirimi kaydedilemedi (HTTP {response.status_code})."
        )


def submit_ai_coupon_runs(
    *,
    request_id: str,
    session_id: str,
    coupon_date: date,
    ai_model: str,
    coupons: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Persist two validated AI coupons through the authenticated RPC."""
    normalized_ai_model = str(ai_model).strip()
    if normalized_ai_model not in AI_COUPON_ALLOWED_MODELS:
        raise DatabaseError(
            "AI modeli veritabanındaki izinli listede değil: "
            f"{normalized_ai_model or '(boş)'}. "
            "Google, Groq ve NVIDIA model ayarlarını izinli model değerleriyle eşleştirin."
        )
    db = get_authenticated_db()
    requested_markets: set[tuple[int, str]] = set()
    for coupon in coupons:
        for pick in coupon.get("picks", []):
            market_key = (
                int(pick["match_id"]),
                " ".join(str(pick["market"]).casefold().split()),
            )
            if market_key in requested_markets:
                load_ai_coupon_runs.clear()
                load_ai_coupon_market_keys.clear()
                raise DatabaseError(
                    "Gönderilen kupon çiftinde aynı maç-pazar seçimi tekrarlanıyor. "
                    "Tekrar etmeyen kuponları yeniden oluşturun."
                )
            requested_markets.add(market_key)

    match_ids = sorted({match_id for match_id, _market in requested_markets})
    own_runs = db.select_all(
        "ai_coupon_runs",
        columns="id",
        filters={"request_id": f"eq.{request_id}"},
        order="id.asc",
    )
    own_run_ids = {int(row["id"]) for row in own_runs}
    existing_markets: set[tuple[int, str]] = set()
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        rows = db.select_all(
            "ai_coupon_selections",
            columns="coupon_id,match_id,market",
            filters={"match_id": f"in.({','.join(map(str, chunk))})"},
            order="coupon_id.asc,id.asc",
        )
        existing_markets.update(
            (
                int(row["match_id"]),
                " ".join(str(row["market"]).casefold().split()),
            )
            for row in rows
            if int(row["coupon_id"]) not in own_run_ids
        )
    if requested_markets & existing_markets:
        load_ai_coupon_runs.clear()
        load_ai_coupon_market_keys.clear()
        raise DatabaseError(
            "Kaydedilmiş başka bir kupon aynı maçın aynı pazarını kullanıyor. "
            "Kuponlar güncellendi; tekrar etmeyen seçenekleri yeniden oluşturun."
        )

    rows = db.rpc(
        "create_ai_coupon_runs",
        {
            "p_request_id": request_id,
            "p_session_id": session_id,
            "p_coupon_date": coupon_date.isoformat(),
            "p_ai_model": ai_model,
            "p_coupons": coupons,
        },
    )
    if len(rows) != 2:
        raise DatabaseError("AI kupon kayıtları eksik veya tutarsız döndü.")
    load_ai_coupon_runs.clear()
    load_ai_coupon_market_keys.clear()
    load_ai_coupon_history.clear()
    return rows


@st.cache_data(ttl=15, show_spinner=False)
def load_ai_coupon_market_keys(
    match_ids: tuple[int, ...],
) -> list[tuple[int, str]]:
    """Load previously used match-market pairs for selected fixtures."""
    normalized_ids = tuple(sorted({int(match_id) for match_id in match_ids}))
    if not normalized_ids:
        return []
    rows = get_db().select_all(
        "ai_coupon_selections",
        columns="match_id,market",
        filters={"match_id": f"in.({','.join(map(str, normalized_ids))})"},
        order="coupon_id.asc,id.asc",
    )
    return sorted(
        {
            (
                int(row["match_id"]),
                " ".join(str(row["market"]).casefold().split()),
            )
            for row in rows
        }
    )


def _coupon_quotes_at_creation(
    db: PublicSupabaseRestClient,
    runs: list[dict[str, Any]],
    selections: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Resolve each selection against the last quote available when its coupon was saved."""
    created = {int(run["id"]): datetime.fromisoformat(run["created_at"]) for run in runs}
    targets: dict[int, list[tuple[int, datetime]]] = {}
    for item in selections:
        targets.setdefault(int(item["match_id"]), []).append(
            (int(item["id"]), created[int(item["coupon_id"])])
        )

    # Fetch lightweight timestamps first. A fixture may appear on several coupons
    # at different times, and fetching every historical market payload is expensive.
    match_ids = sorted(targets)
    quote_ids: dict[int, int] = {}
    quotes: dict[int, dict[str, Any]] = {}
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        cutoff = max(at for mid in chunk for _, at in targets[mid])
        try:
            times = db.select_all(
                "odds_quote_history",
                columns="id,match_id,captured_at",
                filters={
                    "match_id": f"in.({','.join(map(str, chunk))})",
                    "bookmaker": "eq.iddaa.com",
                    "captured_at": f"lte.{cutoff.isoformat()}",
                },
                order="captured_at.desc,id.desc",
            )
        except DatabaseError:
            continue
        for row in times:
            captured = datetime.fromisoformat(row["captured_at"])
            for selection_id, at in targets[int(row["match_id"])]:
                if captured <= at:
                    quote_ids.setdefault(selection_id, int(row["id"]))

    ids = sorted(set(quote_ids.values()))
    for offset in range(0, len(ids), 50):
        try:
            rows = db.select_all(
                "odds_quote_history",
                columns="id,match_id,captured_at,odds",
                filters={"id": f"in.({','.join(map(str, ids[offset : offset + 50]))})"},
            )
        except DatabaseError:
            continue
        quotes.update({int(row["id"]): row for row in rows})
    return {sid: quotes[qid] for sid, qid in quote_ids.items() if qid in quotes}


@st.cache_data(ttl=30, show_spinner=False)
def load_ai_coupon_runs(coupon_date: date) -> list[dict[str, Any]]:
    """Load saved coupon cards and their settled selections for one day."""
    db = get_db()
    runs = db.select(
        "ai_coupon_runs",
        columns="id,coupon_date,variant,ai_model,status,created_at,settled_at",
        filters={"coupon_date": f"eq.{coupon_date.isoformat()}"},
        limit=100,
        order="created_at.desc,id.desc",
    )
    run_ids = [int(row["id"]) for row in runs if row.get("id") is not None]
    selections: list[dict[str, Any]] = []
    for offset in range(0, len(run_ids), 100):
        chunk = run_ids[offset : offset + 100]
        if chunk:
            selections.extend(
                db.select_all(
                    "ai_coupon_selections",
                    columns=(
                        "id,coupon_id,match_id,market,market_family,model_probability,"
                        "source_reason,ai_reason,settlement,status,settled_at"
                    ),
                    filters={"coupon_id": f"in.({','.join(map(str, chunk))})"},
                    order="coupon_id.asc,id.asc",
                )
            )
    by_coupon: dict[int, list[dict[str, Any]]] = {}
    for selection in selections:
        by_coupon.setdefault(int(selection["coupon_id"]), []).append(selection)
    quotes = _coupon_quotes_at_creation(db, runs, selections)
    return [
        row
        | {
            "selections": [
                selection
                | {"odds_quote": quotes.get(int(selection["id"]))}
                for selection in by_coupon.get(int(row["id"]), [])
            ]
        }
        for row in runs
    ]


def load_recent_coupon_reasons(team_names: dict[int, str]) -> list[tuple[str, str]]:
    """Read just the last 100 explanations, including pending and future fixtures."""
    rows = get_db().select(
        "ai_coupon_selections", columns="ai_reason,matches(home_team_id,away_team_id)",
        filters={"ai_reason": "not.is.null"}, order="id.desc", limit=100,
    )
    history = []
    for row in rows:
        match = row.get("matches") or {}
        fixture = " – ".join(
            team_names[key] for key in (match.get("home_team_id"), match.get("away_team_id"))
            if key in team_names
        )
        history.append((row["ai_reason"], fixture))
    return history


@st.cache_data(ttl=30, show_spinner=False)
def load_ai_coupon_history(start_date: date, end_date: date) -> list[dict[str, Any]]:
    """Load saved coupons, selections, and final fixture scores for a date range."""
    if end_date < start_date:
        raise ValueError("Bitiş tarihi başlangıç tarihinden önce olamaz.")

    db = get_db()
    runs = db.select_all(
        "ai_coupon_runs",
        columns="id,coupon_date,variant,ai_model,status,created_at,settled_at",
        filters={
            "coupon_date": f"gte.{start_date.isoformat()}",
            "and": f"(coupon_date.lte.{end_date.isoformat()})",
        },
        order="coupon_date.desc,created_at.desc,id.desc",
    )
    run_ids = [int(row["id"]) for row in runs if row.get("id") is not None]
    selections: list[dict[str, Any]] = []
    for offset in range(0, len(run_ids), 100):
        chunk = run_ids[offset : offset + 100]
        if chunk:
            selections.extend(
                db.select_all(
                    "ai_coupon_selections",
                    columns=(
                        "id,coupon_id,match_id,market,model_probability,ai_reason,status,settled_at"
                    ",settlement"
                    ),
                    filters={"coupon_id": f"in.({','.join(map(str, chunk))})"},
                    order="coupon_id.asc,id.asc",
                )
            )

    match_ids = sorted(
        {int(row["match_id"]) for row in selections if row.get("match_id") is not None}
    )
    matches: dict[int, dict[str, Any]] = {}
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        if chunk:
            rows = db.select_all(
                "matches",
                columns="id,match_date,status,home_score,away_score,home_team_id,away_team_id",
                filters={"id": f"in.({','.join(map(str, chunk))})"},
                order="id.asc",
            )
            matches.update({int(row["id"]): row for row in rows})

    quotes = _coupon_quotes_at_creation(db, runs, selections)
    by_coupon: dict[int, list[dict[str, Any]]] = {}
    for selection in selections:
        match = matches.get(int(selection["match_id"]), {})
        by_coupon.setdefault(int(selection["coupon_id"]), []).append(
            selection
            | {
                "match": match,
                "odds_quote": quotes.get(int(selection["id"])),
            }
        )
    return [row | {"selections": by_coupon.get(int(row["id"]), [])} for row in runs]


@st.cache_data(ttl=900, show_spinner=False)
def load_ai_coupon_learning_summary() -> list[dict[str, Any]]:
    """Load aggregate settled coupon outcomes used to guide future variants."""
    return get_db().select_all(
        "ai_coupon_learning_summary",
        columns="dimension_type,dimension_key,settled_count,won_count,lost_count,win_rate",
        order="dimension_type.asc,dimension_key.asc",
    )


@st.cache_data(ttl=900, show_spinner=False)
def load_fixture_lineups_for_matches(
    match_ids: tuple[int, ...],
) -> list[dict[str, Any]]:
    """Load saved official lineups for a small set of historical fixtures."""
    normalized_ids = tuple(sorted({int(match_id) for match_id in match_ids}))
    if not normalized_ids:
        return []
    return get_db().select_all(
        "fixture_lineups",
        columns=(
            "match_id,team_id,formation,coach_name,starters,substitutes,confirmed_at"
        ),
        filters={"match_id": f"in.({','.join(map(str, normalized_ids))})"},
        order="match_id.asc,team_id.asc",
    )


@st.cache_data(ttl=900, show_spinner=False)
def load_previous_team_match_history(
    team_ids: tuple[int, ...], before: str
) -> list[dict[str, Any]]:
    """Load a small cross-competition window for each team's latest prior match."""
    normalized_ids = tuple(sorted({int(team_id) for team_id in team_ids}))
    before_utc = pd.to_datetime(before, utc=True, errors="coerce")
    if not normalized_ids or pd.isna(before_utc):
        return []
    db = get_db()
    return db.select(
        "matches",
        columns=(
            "id,league_id,home_team_id,away_team_id,match_date,status,"
            "home_score,away_score"
        ),
        filters={
            "status": "eq.finished",
            "home_score": "not.is.null",
            "away_score": "not.is.null",
            "match_date": f"lt.{before_utc.isoformat()}",
            "or": (
                f"(home_team_id.in.({','.join(map(str, normalized_ids))}),"
                f"away_team_id.in.({','.join(map(str, normalized_ids))}))"
            ),
        },
        limit=100,
        order="match_date.desc,id.desc",
    )


def _completed_match_filters(
    league_ids: tuple[int, ...] | None, team_ids: tuple[int, ...] | None
) -> dict[str, str | int]:
    filters: dict[str, str | int] = {
        "status": "eq.finished",
        "home_score": "not.is.null",
        "away_score": "not.is.null",
    }
    if league_ids is not None:
        normalized_leagues = tuple(sorted({int(league_id) for league_id in league_ids}))
        if not normalized_leagues:
            raise ValueError("An empty league filter cannot be converted to a database query")
        filters["league_id"] = (
            f"eq.{normalized_leagues[0]}" if len(normalized_leagues) == 1
            else f"in.({','.join(map(str, normalized_leagues))})"
        )
    if team_ids is not None:
        normalized_ids = tuple(sorted({int(team_id) for team_id in team_ids}))
        if not normalized_ids:
            raise ValueError("An empty team filter cannot be converted to a database query")
        id_list = ",".join(map(str, normalized_ids))
        filters["or"] = f"(home_team_id.in.({id_list}),away_team_id.in.({id_list}))"
    return filters


@st.cache_data(ttl=900, show_spinner=False)
def count_completed_match_history(
    league_ids: tuple[int, ...] | None = None, team_ids: tuple[int, ...] | None = None
) -> int:
    """Count filtered completed matches without downloading their rows."""
    if team_ids is not None and not team_ids:
        return 0
    if league_ids is not None and not league_ids:
        return 0
    return get_db().count("matches", filters=_completed_match_filters(league_ids, team_ids))


@st.cache_data(ttl=900, show_spinner="Maç istatistikleri yükleniyor…")
def load_completed_match_history(
    *,
    offset: int = 0,
    limit: int = 200,
    league_ids: tuple[int, ...] | None = None,
    team_ids: tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Read one page of filtered completed history for the archive."""
    if offset < 0 or limit < 1 or limit > 1_000:
        raise ValueError("Archive page bounds are invalid")
    if league_ids is not None and not league_ids:
        return []
    if team_ids is not None and not team_ids:
        return []
    return get_db().select(
        "matches",
        columns=(
            "id,league_id,home_team_id,away_team_id,match_date,status,"
            "home_score,away_score,home_halftime_score,away_halftime_score,home_xg,away_xg,home_xa,away_xa,"
            "home_corners,away_corners,home_shots,away_shots,home_shots_on_target,away_shots_on_target,"
            "home_possession,away_possession"
        ),
        filters=_completed_match_filters(league_ids, team_ids),
        limit=limit,
        offset=offset,
        order="match_date.desc,id.desc",
    )


@st.cache_data(ttl=900, show_spinner=False)
def load_recent_team_matches(
    league_id: int | None, team_ids: tuple[int, ...], before: str, *, limit: int = 5
) -> list[dict[str, Any]]:
    """Read each requested team's latest completed matches, optionally by league."""
    before_utc = pd.to_datetime(before, utc=True, errors="coerce")
    if pd.isna(before_utc):
        return []
    before_filter = before_utc.isoformat()
    columns = (
        "id,league_id,home_team_id,away_team_id,match_date,home_score,away_score,home_xg,away_xg,"
        "home_shots,away_shots,home_shots_on_target,away_shots_on_target,home_possession,away_possession,"
        "expected_metrics_checked_at"
    )
    team_matches: dict[int, dict[int, dict[str, Any]]] = {}
    for team_id in sorted({int(value) for value in team_ids}):
        filters = {
            "status": "eq.finished",
            "home_score": "not.is.null",
            "away_score": "not.is.null",
            "match_date": f"lt.{before_filter}",
            "or": f"(home_team_id.eq.{team_id},away_team_id.eq.{team_id})",
        }
        if league_id is not None:
            filters["league_id"] = f"eq.{int(league_id)}"
        rows = get_db().select(
            "matches",
            columns=columns,
            filters=filters,
            limit=limit,
            order="match_date.desc,id.desc",
        )
        team_matches[team_id] = {int(row["id"]): row for row in rows}
    return sorted(
        (row for rows in team_matches.values() for row in rows.values()),
        key=lambda row: (str(row.get("match_date", "")), int(row.get("id", 0))),
        reverse=True,
    )


@st.cache_data(ttl=300, show_spinner=False)
def load_match_statistics_check_times(
    match_ids: tuple[int, ...],
) -> dict[int, str | None]:
    """Read the last provider-statistics lookup time for a small match sample."""
    normalized_ids = tuple(sorted({int(match_id) for match_id in match_ids}))
    if not normalized_ids:
        return {}
    rows = get_db().select_all(
        "matches",
        columns="id,expected_metrics_checked_at",
        filters={"id": f"in.({','.join(map(str, normalized_ids))})"},
    )
    return {
        int(row["id"]): row.get("expected_metrics_checked_at")
        for row in rows
        if row.get("id") is not None
    }


@st.cache_data(ttl=900, show_spinner=False)
def load_league_match_history(league_id: int) -> list[dict[str, Any]]:
    """Load only the score fields needed by league-level forecast baselines."""
    return get_db().select_all(
        "matches",
        columns=(
            "id,league_id,home_team_id,away_team_id,match_date,status,"
            "home_score,away_score,home_halftime_score,away_halftime_score,"
            "home_xg,away_xg,home_xa,away_xa,home_corners,away_corners,"
            "home_shots,away_shots,home_shots_on_target,away_shots_on_target,"
            "home_possession,away_possession,expected_metrics_checked_at"
        ),
        filters={
            "status": "eq.finished",
            "home_score": "not.is.null",
            "away_score": "not.is.null",
            "league_id": f"eq.{int(league_id)}",
        },
        order="match_date.desc,id.desc",
    )


@st.cache_data(ttl=900, show_spinner=False)
def load_reference_catalog() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read team and league names used to label stored match statistics."""
    db = get_db()
    return (
        pd.DataFrame(db.select_all("teams", columns="id,name")),
        pd.DataFrame(db.select_all("leagues", columns="id,name,country")),
    )


@st.cache_data(ttl=300, show_spinner="Günün maçları ve oranları yükleniyor…")
def load_match_day(
    match_day: date,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read fixtures and IdDaa quotes for one Istanbul calendar day."""
    started_at = perf_counter()
    istanbul = ZoneInfo("Europe/Istanbul")
    start = datetime.combine(match_day, time.min, tzinfo=istanbul).astimezone(timezone.utc)
    end = datetime.combine(date.fromordinal(match_day.toordinal() + 1), time.min, tzinfo=istanbul).astimezone(timezone.utc)
    db = get_db()
    matches = db.select_all(
        "matches",
        columns="id,league_id,home_team_id,away_team_id,match_date,status",
        filters={"match_date": f"gte.{start.isoformat()}", "and": f"(match_date.lt.{end.isoformat()})"},
        order="match_date.asc,id.asc",
    )
    matches_loaded_at = perf_counter()
    # The odds collector may run before kickoff day (and retry later), so quote
    # capture time is not a reliable way to find quotes for a selected fixture.
    # Query by the fixture IDs and keep the latest capture in the UI instead.
    now = datetime.now(timezone.utc)
    match_ids = [
        int(row["id"])
        for row in matches
        if row.get("id") is not None
        and str(row.get("status") or "").casefold() not in {"live", "finished"}
        and pd.to_datetime(row.get("match_date"), utc=True, errors="coerce") > pd.Timestamp(now)
    ]
    quotes: list[dict[str, Any]] = []
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        if not chunk:
            continue
        quotes.extend(
            db.rpc("latest_iddaa_quotes", {"p_match_ids": chunk})
        )
    quotes_loaded_at = perf_counter()
    analyses: list[dict[str, Any]] = []
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        if not chunk:
            continue
        try:
            analyses.extend(
                db.select_all(
                    "match_analysis_cache",
                    columns=(
                        "match_id,league_id,home_team_id,away_team_id,match_date,"
                        "model_version,calculated_at,analysis_json"
                    ),
                    filters={"match_id": f"in.({','.join(map(str, chunk))})"},
                    order="match_id.asc",
                )
            )
        except DatabaseError:
            # Keep the app usable while the cache migration is rolling out.
            analyses = []
            break
    lineups_by_match: dict[int, list[dict[str, Any]]] = {}
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        if not chunk:
            continue
        try:
            lineup_rows = db.select_all(
                "fixture_lineups",
                columns=(
                    "match_id,team_id,formation,coach_name,starters,substitutes,confirmed_at"
                ),
                filters={"match_id": f"in.({','.join(map(str, chunk))})"},
                order="match_id.asc,team_id.asc",
            )
        except DatabaseError:
            # Keep fixture cards available if the optional lineup table is absent.
            lineups_by_match = {}
            break
        for lineup in lineup_rows:
            try:
                lineups_by_match.setdefault(int(lineup["match_id"]), []).append(lineup)
            except (KeyError, TypeError, ValueError):
                continue
    for match in matches:
        try:
            match["fixture_lineups"] = lineups_by_match.get(int(match["id"]), [])
        except (KeyError, TypeError, ValueError):
            match["fixture_lineups"] = []
    LOG.info(
        "Match-day data loaded: matches=%d quotes=%d analyses=%d total=%.3fs "
        "(fixtures=%.3fs quotes=%.3fs related=%.3fs)",
        len(matches),
        len(quotes),
        len(analyses),
        perf_counter() - started_at,
        matches_loaded_at - started_at,
        quotes_loaded_at - matches_loaded_at,
        perf_counter() - quotes_loaded_at,
    )
    return matches, quotes, analyses


@st.cache_data(ttl=86_400, show_spinner=False)
def load_iddaa_market_labels() -> dict[str, str]:
    """Read IdDaa's current names for stored sport-type/market-code pairs."""
    session = requests.Session()
    # Match the odds collector: local/host proxy settings can block this source.
    session.trust_env = False
    response = session.get(
        "https://sportsbookv2.iddaa.com/sportsbook/get_market_config",
        headers={"Accept": "application/json", "User-Agent": "mac-analiz-app/1.0"},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("isSuccess"):
        return {}

    groups = payload.get("data", {}).get("dmsg", {})
    labels: dict[str, str] = {}
    labels_by_code: dict[int, set[str]] = {}
    if not isinstance(groups, dict):
        return labels
    for group in groups.values():
        if not isinstance(group, dict) or not group.get("n"):
            continue
        for key in group.get("m", []):
            try:
                sport_type, market_code = (int(part) for part in str(key).split("_", 1))
            except (TypeError, ValueError):
                continue
            labels[f"{sport_type}:{market_code}"] = str(group["n"])
            labels_by_code.setdefault(market_code, set()).add(str(group["n"]))
    # Older stored quotes do not include sport_type. Use a code-only label only
    # when IdDaa assigns that code the same category across sport types.
    for market_code, names in labels_by_code.items():
        if len(names) == 1:
            labels[str(market_code)] = next(iter(names))
    return labels
