"""Persist nightly forecast and recent-form data for fast match-card rendering."""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from app.main import (
    ANALYSIS_MODEL_VERSION,
    XG_SHADOW_MODEL_VERSION,
    build_precomputed_match_analysis,
)
from app.forecast import model_match_forecast, tune_recent_form_prior
from app.market_mapping import iddaa_fair_probabilities
from app.ai_match_analysis import (
    MatchAnalysisAIError,
    build_compatible_match_analysis_context,
    confirmed_lineup_context,
    generate_match_ai_packages,
    iddaa_odds_revision,
    previous_match_ids_for_fixture,
    previous_lineup_context,
)
from config.settings import get_optional_setting, get_supabase_admin_settings
from db.db_client import DatabaseError, SupabaseRestClient

MATCH_COLUMNS = (
    "id,league_id,home_team_id,away_team_id,match_date,status"
)
HISTORY_COLUMNS = (
    "id,league_id,home_team_id,away_team_id,match_date,status,home_score,away_score,"
    "home_halftime_score,away_halftime_score,home_xg,away_xg,home_xa,away_xa,"
    "home_corners,away_corners,home_shots,away_shots,home_shots_on_target,away_shots_on_target,"
    "home_possession,away_possession,expected_metrics_checked_at"
)
AI_MATCHES_PER_REQUEST = 8
# The compact AI prompt can still consume several thousand tokens per batch.
# Leave room for provider rolling-window TPM limits before starting another batch.
AI_SECONDS_BETWEEN_REQUESTS = 65
AI_FALLBACK_DELAY_SECONDS = 5
AI_REQUEST_TIMEOUT_SECONDS = 20
ISTANBUL = ZoneInfo("Europe/Istanbul")
COMMENTARY_PROMPT_REVISION = "structured_match_prompt_v6"
NUMERIC_HISTORY_COLUMNS = (
    "id",
    "league_id",
    "home_team_id",
    "away_team_id",
    "home_score",
    "away_score",
    "home_halftime_score",
    "away_halftime_score",
    "home_xg",
    "away_xg",
    "home_xa",
    "away_xa",
    "home_corners",
    "away_corners",
    "home_shots",
    "away_shots",
    "home_shots_on_target",
    "away_shots_on_target",
    "home_possession",
    "away_possession",
)


def _forecast_horizon_key(lead_minutes: float) -> str:
    if lead_minutes <= 60:
        return "0_1h"
    if lead_minutes <= 360:
        return "1_6h"
    if lead_minutes <= 1_440:
        return "6_24h"
    return "24h_plus"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _load_league_history(db: SupabaseRestClient, league_id: int) -> pd.DataFrame:
    records = db.select_all(
        "matches",
        columns=HISTORY_COLUMNS,
        filters={
            "status": "eq.finished",
            "home_score": "not.is.null",
            "away_score": "not.is.null",
            "league_id": f"eq.{league_id}",
        },
        order="match_date.desc,id.desc",
    )
    history = pd.DataFrame(records)
    if history.empty:
        return history
    history["match_date"] = pd.to_datetime(
        history["match_date"], utc=True, errors="coerce"
    )
    for column in NUMERIC_HISTORY_COLUMNS:
        if column not in history:
            history[column] = pd.NA
        history[column] = pd.to_numeric(history[column], errors="coerce")
    return history.dropna(subset=["match_date"])


def _load_previous_match_context(
    db: SupabaseRestClient, fixtures: list[dict[str, Any]]
) -> tuple[pd.DataFrame, dict[int, list[dict[str, Any]]]]:
    """Load recent-match inputs in batches instead of issuing queries per fixture."""
    team_ids: set[int] = set()
    kickoff_values: list[pd.Timestamp] = []
    for fixture in fixtures:
        try:
            team_ids.update(
                (int(fixture["home_team_id"]), int(fixture["away_team_id"]))
            )
            kickoff = pd.to_datetime(fixture["match_date"], utc=True, errors="coerce")
        except (KeyError, TypeError, ValueError):
            continue
        if not pd.isna(kickoff):
            kickoff_values.append(kickoff)

    if not team_ids or not kickoff_values:
        return pd.DataFrame(), {}

    latest_kickoff = max(kickoff_values)
    match_columns = (
        "id,league_id,home_team_id,away_team_id,match_date,status,"
        "home_score,away_score"
    )
    prior_matches: list[dict[str, Any]] = []
    sorted_team_ids = sorted(team_ids)
    for offset in range(0, len(sorted_team_ids), 100):
        team_chunk = sorted_team_ids[offset : offset + 100]
        id_list = ",".join(map(str, team_chunk))
        prior_matches.extend(
            db.select_all(
                "matches",
                columns=match_columns,
                filters={
                    "status": "eq.finished",
                    "home_score": "not.is.null",
                    "away_score": "not.is.null",
                    "match_date": f"lt.{latest_kickoff.isoformat()}",
                    "or": (
                        f"(home_team_id.in.({id_list}),"
                        f"away_team_id.in.({id_list}))"
                    ),
                },
                order="match_date.desc,id.desc",
            )
        )

    prior_history = pd.DataFrame(prior_matches)
    if prior_history.empty:
        return prior_history, {}
    prior_history["match_date"] = pd.to_datetime(
        prior_history["match_date"], utc=True, errors="coerce"
    )
    for column in ("id", "league_id", "home_team_id", "away_team_id"):
        prior_history[column] = pd.to_numeric(prior_history[column], errors="coerce")
    prior_history = prior_history.dropna(
        subset=["id", "league_id", "home_team_id", "away_team_id", "match_date"]
    )
    lineup_match_ids: set[int] = set()
    for fixture in fixtures:
        try:
            fixture_date = pd.to_datetime(
                fixture["match_date"], utc=True, errors="coerce"
            )
            fixture_row = {
                "home_team_id": fixture["home_team_id"],
                "away_team_id": fixture["away_team_id"],
                "kickoff": fixture_date,
            }
        except (KeyError, TypeError, ValueError):
            continue
        if pd.isna(fixture_date):
            continue
        candidates = prior_history[prior_history["match_date"] < fixture_date]
        lineup_match_ids.update(
            previous_match_ids_for_fixture(fixture_row, candidates).values()
        )

    match_ids = sorted(lineup_match_ids)
    lineups_by_match: dict[int, list[dict[str, Any]]] = {}
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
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
            return prior_history, {}
        for lineup in lineup_rows:
            try:
                lineups_by_match.setdefault(int(lineup["match_id"]), []).append(lineup)
            except (KeyError, TypeError, ValueError):
                continue
    return prior_history, lineups_by_match


def _load_commentary_feedback_summary(
    db: SupabaseRestClient, *, now: datetime
) -> dict[str, Any] | None:
    """Aggregate recent anonymous feedback without loading identities or comment text."""
    since = (now - pd.Timedelta(days=30)).isoformat()
    try:
        feedback = db.select_all(
            "ai_analysis_feedback",
            columns="helpful,issue_codes",
            filters={"created_at": f"gte.{since}"},
            order="created_at.desc,id.desc",
        )
    except DatabaseError as exc:
        print(f"AI commentary feedback lookup skipped: {type(exc).__name__}")
        return None
    if len(feedback) < 5:
        return None
    helpful_count = sum(bool(row.get("helpful")) for row in feedback)
    issue_counts: dict[str, int] = {}
    allowed = {"generic", "missing_data", "unclear_reasoning", "data_error"}
    for row in feedback:
        codes = row.get("issue_codes") or []
        if not isinstance(codes, list):
            continue
        for code in set(codes) & allowed:
            issue_counts[code] = issue_counts.get(code, 0) + 1
    return {
        "period_days": 30,
        "sample_size": len(feedback),
        "helpful_rate": helpful_count / len(feedback),
        "issue_counts": issue_counts,
    }


def _commentary_lineup_revision(row: dict[str, Any]) -> str:
    """Hash lineup content while ignoring polling timestamps."""
    sources = (
        confirmed_lineup_context(row),
        previous_lineup_context(row),
        previous_lineup_context(row, include_confirmed=True),
    )
    normalized = []
    for source in sources:
        teams = []
        for team in (source or {}).get("teams", []):
            teams.append(
                {
                    key: team.get(key)
                    for key in (
                        "team", "formation", "coach", "starters", "substitutes",
                        "previous_match_id", "previous_match_date", "previous_competition",
                    )
                }
            )
        normalized.append(teams)
    payload = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def collect_match_analysis_cache(
    db: SupabaseRestClient, *, now: datetime | None = None
) -> list[dict[str, Any]]:
    """Cache upcoming forecasts and generate AI commentary for today's fixtures."""
    reference = now or datetime.now(timezone.utc)
    if reference.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    reference = reference.astimezone(timezone.utc)
    daily_fixture_date = reference.astimezone(ISTANBUL).date()
    cache_until = reference + pd.Timedelta(hours=36)
    fixtures = db.select_all(
        "matches",
        columns=MATCH_COLUMNS,
        filters={
            "status": "eq.scheduled",
            "match_date": f"gt.{reference.isoformat()}",
            "and": f"(match_date.lt.{cache_until.isoformat()})",
        },
        order="match_date.asc,id.asc",
    )
    commentary_feedback = _load_commentary_feedback_summary(db, now=reference)
    feedback_revision = hashlib.sha256(
        json.dumps(
            {
                "prompt_revision": COMMENTARY_PROMPT_REVISION,
                "feedback": commentary_feedback,
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if commentary_feedback:
        print(
            "Recent AI commentary feedback summary: "
            f"{commentary_feedback['sample_size']} votes; aggregate style guidance enabled."
        )
    cached_ai: dict[int, dict[str, Any]] = {}
    preserve_existing_ai = (
        get_optional_setting("AI_MISSING_ONLY").lower() == "true"
    )
    fixture_ids = [str(item["id"]) for item in fixtures if item.get("id") is not None]
    latest_odds: dict[int, dict[str, Any]] = {}
    for offset in range(0, len(fixture_ids), 100):
        chunk = fixture_ids[offset : offset + 100]
        if not chunk:
            continue
        quote_rows = db.select_all(
            "odds_quote_history",
            columns="id,match_id,bookmaker,odds,captured_at,source_updated_at",
            filters={
                "bookmaker": "eq.iddaa.com",
                "match_id": f"in.({','.join(chunk)})",
            },
            order="captured_at.asc,id.asc",
        )
        for quote in quote_rows:
            try:
                captured_at = pd.to_datetime(quote.get("captured_at"), utc=True, errors="coerce")
                if pd.isna(captured_at) or captured_at > pd.Timestamp(reference):
                    continue
                latest_odds[int(quote["match_id"])] = quote
            except (KeyError, TypeError, ValueError):
                continue
    lineups_by_match: dict[int, list[dict[str, Any]]] = {}
    for offset in range(0, len(fixture_ids), 100):
        chunk = fixture_ids[offset : offset + 100]
        if not chunk:
            continue
        try:
            lineup_rows = db.select_all(
                "fixture_lineups",
                columns=(
                    "match_id,team_id,formation,coach_name,starters,substitutes,confirmed_at"
                ),
                filters={"match_id": f"in.({','.join(chunk)})"},
                order="match_id.asc,team_id.asc",
            )
        except DatabaseError as exc:
            print(f"Confirmed lineup lookup skipped: {type(exc).__name__}")
            lineups_by_match = {}
            break
        for lineup in lineup_rows:
            try:
                lineups_by_match.setdefault(int(lineup["match_id"]), []).append(lineup)
            except (KeyError, TypeError, ValueError):
                continue
    try:
        previous_match_history, previous_lineups_by_match = _load_previous_match_context(
            db, fixtures
        )
    except DatabaseError as exc:
        print(f"Previous match context lookup skipped: {type(exc).__name__}")
        previous_match_history = pd.DataFrame()
        previous_lineups_by_match = {}
    for offset in range(0, len(fixture_ids), 100):
        cached_rows = db.select_all(
            "match_analysis_cache",
            columns="match_id,model_version,analysis_json",
            filters={"match_id": f"in.({','.join(fixture_ids[offset:offset + 100])})"},
            order="match_id.asc",
        )
        for cached in cached_rows:
            cached_analysis = cached.get("analysis_json") or {}
            if (
                cached.get("model_version") == ANALYSIS_MODEL_VERSION
                and isinstance(cached_analysis, dict)
                and cached_analysis.get("ai_analysis")
                and (
                    preserve_existing_ai
                    or cached_analysis.get("commentary_feedback_revision")
                    == feedback_revision
                )
            ):
                cached_ai[int(cached["match_id"])] = {
                    "analysis": cached_analysis["ai_analysis"],
                    "risk_selections": cached_analysis.get("ai_risk_selections") or {},
                    "lineup_revision": cached_analysis.get("commentary_lineup_revision"),
                    "odds_revision": cached_analysis.get("commentary_odds_revision"),
                }
    team_names = {
        int(item["id"]): str(item["name"])
        for item in db.select_all("teams", columns="id,name")
        if item.get("id") is not None and item.get("name")
    }
    league_names = {
        int(item["id"]): str(item["name"])
        for item in db.select_all("leagues", columns="id,name")
        if item.get("id") is not None and item.get("name")
    }
    def api_key_setting(name: str) -> str:
        # Secrets pasted from consoles can contain line breaks or a BOM.
        return "".join(get_optional_setting(name).replace("\ufeff", "").split())

    google_api_key = api_key_setting("GOOGLE_API_KEY")
    google_model = get_optional_setting("GOOGLE_MODEL", "gemini-3.8-flash")
    # Groq is attempted first because its key/model were verified and this
    # nightly task needs short, compact responses. Keep NVIDIA and Gemini as
    # fallbacks so a quota or provider outage does not block all AI output.
    fallback_providers = [
        {
            "provider": "openai_compatible",
            "name": "Groq",
            "api_key": api_key_setting("GROQ_API_KEY"),
            "base_url": "https://api.groq.com/openai/v1",
            "model": get_optional_setting("GROQ_MODEL", "openai/gpt-oss-20b"),
            "strict_json_schema": "true",
            "reasoning_effort": "low",
            "max_output_tokens": 2400,
            "request_timeout_seconds": 20,
            "request_delay_seconds": 15,
        },
        {
            "provider": "openai_compatible",
            "name": "NVIDIA NIM",
            "api_key": api_key_setting("NVIDIA_API_KEY"),
            "base_url": "https://integrate.api.nvidia.com/v1",
            "model": get_optional_setting(
                "NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"
            ),
            "strict_json_schema": False,
            "max_output_tokens": 2600,
            "extra_body": {
                "chat_template_kwargs": {
                    "enable_thinking": False,
                    "force_nonempty_content": True,
                }
            },
            "request_timeout_seconds": 90,
            "request_delay_seconds": 5,
        },
        {
            "provider": "google",
            "name": "Google Gemini",
            "api_key": google_api_key,
            "model": google_model,
            "request_timeout_seconds": 45,
            "request_delay_seconds": 5,
        },
    ]
    has_ai_provider = bool(google_api_key or any(item["api_key"] for item in fallback_providers))
    ai_failures = 0
    if not has_ai_provider:
        print("No AI provider API key is configured; nightly AI commentary will not be generated.")
    histories: dict[int, pd.DataFrame] = {}
    tuning_by_league: dict[int, dict[str, Any] | None] = {}
    rows: list[dict[str, Any]] = []
    forecast_snapshots: list[dict[str, Any]] = []
    cache_row_by_match: dict[int, dict[str, Any]] = {}
    ai_contexts: list[dict[str, Any]] = []
    analysis_by_match: dict[int, dict[str, Any]] = {}
    daily_fixture_count = 0
    for fixture in fixtures:
        try:
            league_id = int(fixture["league_id"])
            match_id = int(fixture["id"])
            home_team_id = int(fixture["home_team_id"])
            away_team_id = int(fixture["away_team_id"])
            match_date = pd.to_datetime(fixture["match_date"], utc=True, errors="coerce")
            if pd.isna(match_date):
                continue
        except (KeyError, TypeError, ValueError):
            continue

        if league_id not in histories:
            histories[league_id] = _load_league_history(db, league_id)
            tuning_by_league[league_id] = (
                tune_recent_form_prior(histories[league_id])
                if not histories[league_id].empty
                else None
            )
        row = {
            **fixture,
            "id": match_id,
            "league_id": league_id,
            "home_team_id": home_team_id,
            "away_team_id": away_team_id,
            "match_date": match_date,
            "kickoff": match_date,
            "home_name": team_names.get(home_team_id, f"Ev sahibi {home_team_id}"),
            "away_name": team_names.get(away_team_id, f"Deplasman {away_team_id}"),
            "league_name": league_names.get(league_id, ""),
            "league_label": league_names.get(league_id, ""),
            "fixture_lineups": lineups_by_match.get(match_id, []),
            "iddaa_odds_quote": latest_odds.get(match_id),
        }
        fixture_history = previous_match_history
        if not fixture_history.empty:
            fixture_history = fixture_history[
                fixture_history["match_date"] < match_date
            ]
        prior_matches = fixture_history.to_dict("records")
        prior_match_ids = previous_match_ids_for_fixture(
            row, fixture_history.reset_index(drop=True)
        )
        prior_dates = {
            int(item["id"]): pd.to_datetime(item["match_date"], utc=True).isoformat()
            for item in prior_matches
        }
        prior_competitions = {
            int(item["id"]): league_names.get(int(item["league_id"]))
            for item in prior_matches
        }
        selected_previous_ids = set(prior_match_ids.values())
        row["previous_fixture_lineups"] = [
            lineup | {
                "previous_match_date": prior_dates.get(int(lineup["match_id"])),
                "previous_competition": prior_competitions.get(int(lineup["match_id"])),
            }
            for previous_id in selected_previous_ids
            for lineup in previous_lineups_by_match.get(previous_id, [])
        ]
        analysis = build_precomputed_match_analysis(
            row, histories[league_id], tuning_by_league[league_id]
        )
        forecast = analysis.get("forecast")
        if isinstance(forecast, dict):
            lead_minutes = (match_date - pd.Timestamp(reference)).total_seconds() / 60
            if lead_minutes > 0:
                quote = latest_odds.get(match_id)
                candidate_forecasts = [(ANALYSIS_MODEL_VERSION, forecast)]
                xg_forecast = model_match_forecast(
                    row,
                    histories[league_id],
                    tuning_by_league[league_id],
                    use_xg=True,
                )
                if isinstance(xg_forecast, dict):
                    candidate_forecasts.append((XG_SHADOW_MODEL_VERSION, xg_forecast))
                iddaa_probabilities = iddaa_fair_probabilities(
                    quote.get("odds") if quote else None
                )
                for candidate_version, candidate_forecast in candidate_forecasts:
                    forecast_snapshots.append({
                        "match_id": match_id,
                        "model_version": candidate_version,
                        "horizon_key": _forecast_horizon_key(lead_minutes),
                        "captured_at": reference.isoformat(),
                        "kickoff_at": match_date.isoformat(),
                        "lead_minutes": lead_minutes,
                        "prob_home_win": float(candidate_forecast["home_win"]),
                        "prob_draw": float(candidate_forecast["draw"]),
                        "prob_away_win": float(candidate_forecast["away_win"]),
                        "prob_over_2_5": float(candidate_forecast["over_2_5"]),
                        "prob_btts": float(candidate_forecast["btts"]),
                        "iddaa_market_probabilities": iddaa_probabilities,
                        "odds_captured_at": quote.get("captured_at") if quote else None,
                    })
        is_daily_fixture = match_date.tz_convert(ISTANBUL).date() == daily_fixture_date
        if analysis.get("forecast") and is_daily_fixture:
            daily_fixture_count += 1
        if has_ai_provider and analysis.get("forecast") and is_daily_fixture:
            analysis_by_match[match_id] = analysis
            lineup_revision = _commentary_lineup_revision(row)
            odds_revision = iddaa_odds_revision(latest_odds.get(match_id))
            if (
                match_id in cached_ai
                and (
                    preserve_existing_ai
                    or (
                        cached_ai[match_id].get("lineup_revision") == lineup_revision
                        and cached_ai[match_id].get("odds_revision") == odds_revision
                    )
                )
            ):
                ai_package = cached_ai[match_id]
                analysis["ai_analysis"] = ai_package["analysis"]
                analysis["ai_risk_selections"] = ai_package["risk_selections"]
            else:
                ai_context = build_compatible_match_analysis_context(
                    row,
                    histories[league_id],
                    analysis["forecast"],
                    half_forecasts=analysis.get("halves"),
                    commentary_quality_feedback=commentary_feedback,
                    odds_quote=latest_odds.get(match_id),
                )
                ai_context["match_id"] = match_id
                ai_context["model"]["candidate_markets"] = {
                    str(name): float(probability)
                    for name, probability in ai_context["model"]["candidate_markets"].items()
                }
                ai_contexts.append(ai_context)
            analysis["commentary_feedback_revision"] = feedback_revision
            analysis["commentary_lineup_revision"] = lineup_revision
            analysis["commentary_odds_revision"] = iddaa_odds_revision(
                latest_odds.get(match_id)
            )
        cache_row = {
                "match_id": match_id,
                "league_id": league_id,
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                "match_date": match_date.isoformat(),
                "model_version": ANALYSIS_MODEL_VERSION,
                "calculated_at": reference.isoformat(),
                "analysis_json": _json_safe(analysis),
            }
        rows.append(cache_row)
        cache_row_by_match[match_id] = cache_row
    print(
        f"Daily AI scope ({daily_fixture_date.isoformat()} Europe/Istanbul): "
        f"{daily_fixture_count} fixtures; {len(ai_contexts)} new AI analyses required. "
        "Forecasts for other dates remain cached without nightly AI commentary.",
        flush=True,
    )
    # Persist forecasts before AI calls. A provider failure or cancelled
    # AI step must not leave match cards waiting on an empty analysis cache.
    for offset in range(0, len(rows), 100):
        db.upsert(
            "match_analysis_cache",
            rows[offset : offset + 100],
            on_conflict="match_id",
            return_representation=False,
            retry_on_timeout=True,
        )
    for offset in range(0, len(forecast_snapshots), 100):
        db.upsert(
            "forecast_evaluation_snapshots",
            forecast_snapshots[offset : offset + 100],
            on_conflict="match_id,model_version,horizon_key",
            return_representation=False,
            retry_on_timeout=True,
        )
    # Process only today's fixture contexts in kickoff order; future forecasts
    # remain available without requiring an on-demand AI request in the card.
    total_batches = math.ceil(len(ai_contexts) / AI_MATCHES_PER_REQUEST)
    for offset in range(0, len(ai_contexts), AI_MATCHES_PER_REQUEST):
        batch = ai_contexts[offset : offset + AI_MATCHES_PER_REQUEST]
        batch_number = offset // AI_MATCHES_PER_REQUEST + 1
        print(
            f"AI commentary batch {batch_number}/{total_batches} started "
            f"({len(batch)} matches; {len(ai_contexts) - offset} remaining).",
            flush=True,
        )
        if offset:
            time.sleep(AI_SECONDS_BETWEEN_REQUESTS)
        try:
            packages = generate_match_ai_packages(
                batch,
                api_key="",
                model=google_model,
                fallback_providers=fallback_providers,
                request_timeout_seconds=AI_REQUEST_TIMEOUT_SECONDS,
                fallback_delay_seconds=AI_FALLBACK_DELAY_SECONDS,
            )
            for match_id, package in packages.items():
                analysis = analysis_by_match.get(match_id)
                if analysis is not None:
                    analysis["ai_analysis"] = package["analysis"]
                    analysis["ai_risk_selections"] = package["risk_selections"]
                    analysis["ai_commentary_quality"] = package.get("quality", {})
                    cache_row = cache_row_by_match.get(match_id)
                    if cache_row is not None:
                        cache_row["analysis_json"]["ai_analysis"] = package["analysis"]
                        cache_row["analysis_json"]["ai_risk_selections"] = package[
                            "risk_selections"
                        ]
                        cache_row["analysis_json"]["ai_commentary_quality"] = package.get(
                            "quality", {}
                        )
            updated_rows = [
                cache_row_by_match[match_id]
                for match_id in packages
                if match_id in cache_row_by_match
            ]
            if updated_rows:
                db.upsert(
                    "match_analysis_cache",
                    updated_rows,
                    on_conflict="match_id",
                    return_representation=False,
                    retry_on_timeout=True,
                )
            missing = {int(context["match_id"]) for context in batch} - packages.keys()
            ai_failures += len(missing)
            if missing:
                print(f"AI precompute returned no package for matches: {sorted(missing)}")
            print(
                f"AI commentary batch {batch_number}/{total_batches} finished "
                f"({len(packages)}/{len(batch)} matches generated).",
                flush=True,
            )
            quality_rows = [
                package.get("quality", {}) for package in packages.values()
            ]
            if quality_rows:
                long_count = sum(
                    not item.get("within_word_target", True) for item in quality_rows
                )
                missing_heading_count = sum(
                    bool(item.get("missing_headings")) for item in quality_rows
                )
                repeated_sentence_count = sum(
                    int(item.get("repeated_sentence_count", 0)) for item in quality_rows
                )
                print(
                    "AI commentary presentation checks: "
                    f"over 300 words={long_count}, "
                    f"missing sections={missing_heading_count}, "
                    f"repeated sentences={repeated_sentence_count}.",
                    flush=True,
                )
        except MatchAnalysisAIError as exc:
            error_text = str(exc)
            if "HTTP 429" in error_text or "HTTP 503" in error_text:
                remaining = len(ai_contexts) - offset
                ai_failures += remaining
                provider_issue = "rate/quota limit" if "HTTP 429" in error_text else "temporary overload"
                print(
                    f"AI provider {provider_issue}; skipping the remaining "
                    f"{remaining} fixtures for this run: {exc}"
                )
                break
            ai_failures += len(batch)
            print(
                f"AI precompute failed for match batch "
                f"{offset // AI_MATCHES_PER_REQUEST + 1} ({len(batch)} matches): {exc}"
            )
    return rows


def main() -> None:
    settings = get_supabase_admin_settings()
    db = SupabaseRestClient(settings.supabase_url, settings.supabase_service_role_key)
    rows = collect_match_analysis_cache(db)
    db.delete(
        "match_analysis_cache",
        filters={"match_date": f"lt.{datetime.now(timezone.utc).isoformat()}"},
    )
    summary = {
        "fixtures_cached": len(rows),
        "ai_analyses_cached": sum(
            1
            for row in rows
            if row["analysis_json"].get("ai_analysis")
            and pd.to_datetime(row["match_date"], utc=True).tz_convert(ISTANBUL).date()
            == pd.to_datetime(row["calculated_at"], utc=True).tz_convert(ISTANBUL).date()
        ),
        "ai_failures": sum(
            1
            for row in rows
            if row["analysis_json"].get("forecast")
            and pd.to_datetime(row["match_date"], utc=True).tz_convert(ISTANBUL).date()
            == pd.to_datetime(row["calculated_at"], utc=True).tz_convert(ISTANBUL).date()
            and not row["analysis_json"].get("ai_analysis")
        ),
        "model_version": ANALYSIS_MODEL_VERSION,
    }
    print(json.dumps(summary))
    if summary["ai_failures"]:
        print(
            f"WARNING: AI commentary was not generated for {summary['ai_failures']} "
            "fixtures. Forecasts remain cached; check provider quota and API responses above.",
            flush=True,
        )


if __name__ == "__main__":
    main()
