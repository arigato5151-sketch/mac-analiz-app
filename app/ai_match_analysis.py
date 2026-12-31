"""Google Gemini commentary grounded in the app's statistical forecast."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
import re
import time
import unicodedata
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from heapq import nlargest
from itertools import combinations
from typing import Any

import pandas as pd
import requests

from app.commentary_language import turkish_commentary, turkish_input_labels
from app.coupon_evidence import checked_coupon_reason, evidence_angle, pair_writing_plans, reason_pattern, repeated_pattern
from app.coupon_results import coupon_total_odds
from app.market_mapping import full_time_market
from config.nvidia import NVIDIA_API_URL, NVIDIA_REASON_MODEL


class MatchAnalysisAIError(RuntimeError):
    """A safe, user-facing error for AI commentary generation."""


def iddaa_odds_revision(quote: dict[str, Any] | None) -> str:
    """A repeated capture of the same prices does not invalidate commentary."""
    payload = (quote or {}).get("odds")
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _recent_team_scores(
    history: pd.DataFrame, team_id: int, kickoff: pd.Timestamp, league_id: int,
    venue_filter: str | None = None,
) -> list[dict[str, Any]]:
    if history.empty:
        return []
    sample = history[
        (history["league_id"] == league_id)
        & (history["match_date"] < kickoff)
        & (
            (history["home_team_id"] == team_id)
            | (history["away_team_id"] == team_id)
        )
    ]
    if venue_filter == "home":
        sample = sample[sample["home_team_id"] == team_id]
    elif venue_filter == "away":
        sample = sample[sample["away_team_id"] == team_id]
    sample = sample.sort_values(["match_date", "id"], ascending=False).head(5)
    recent: list[dict[str, Any]] = []
    for match in sample.to_dict("records"):
        is_home = int(match["home_team_id"]) == team_id
        scored = int(match["home_score"] if is_home else match["away_score"])
        conceded = int(match["away_score"] if is_home else match["home_score"])
        result = "G" if scored > conceded else "B" if scored == conceded else "M"
        home_halftime = _optional_number(match.get("home_halftime_score"))
        away_halftime = _optional_number(match.get("away_halftime_score"))
        halftime = None
        if home_halftime is not None and away_halftime is not None:
            halftime = {
                "for": int(home_halftime if is_home else away_halftime),
                "against": int(away_halftime if is_home else home_halftime),
            }
        recent.append(
            {
                "date": pd.Timestamp(match["match_date"]).strftime("%Y-%m-%d"),
                "venue": "iç saha" if is_home else "deplasman",
                "score_for_against": f"{scored}-{conceded}",
                "result": result,
                "halftime_goals": halftime,
                "xg_for": _optional_number(
                    match.get("home_xg" if is_home else "away_xg")
                ),
                "xg_against": _optional_number(
                    match.get("away_xg" if is_home else "home_xg")
                ),
                "xa_for": _optional_number(
                    match.get("home_xa" if is_home else "away_xa")
                ),
                "xa_against": _optional_number(
                    match.get("away_xa" if is_home else "home_xa")
                ),
                "corners_for": _optional_number(
                    match.get("home_corners" if is_home else "away_corners")
                ),
                "corners_against": _optional_number(
                    match.get("away_corners" if is_home else "home_corners")
                ),
                "shots_for": _optional_number(
                    match.get("home_shots" if is_home else "away_shots")
                ),
                "shots_against": _optional_number(
                    match.get("away_shots" if is_home else "home_shots")
                ),
                "shots_on_target_for": _optional_number(
                    match.get("home_shots_on_target" if is_home else "away_shots_on_target")
                ),
                "shots_on_target_against": _optional_number(
                    match.get("away_shots_on_target" if is_home else "home_shots_on_target")
                ),
                "possession_for": _optional_number(
                    match.get("home_possession" if is_home else "away_possession")
                ),
                "possession_against": _optional_number(
                    match.get("away_possession" if is_home else "home_possession")
                ),
            }
        )
    return recent


def _optional_number(value: Any) -> float | None:
    """Convert a stored statistic to a finite number without imputing gaps."""
    if value is None or pd.isna(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _without_empty_context(value: Any) -> Any:
    """Omit absent optional inputs while preserving meaningful zero/false values."""
    if isinstance(value, dict):
        cleaned = {
            key: item
            for key, raw in value.items()
            if (item := _without_empty_context(raw)) not in (None, "", [], {})
        }
        return cleaned or None
    if isinstance(value, list):
        cleaned = [
            item
            for raw in value
            if (item := _without_empty_context(raw)) not in (None, "", [], {})
        ]
        return cleaned or None
    return value


def _summarize_recent_team_matches(matches: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize only observed values and report each metric's sample count."""
    metric_keys = {
        "goals_for_per_match": "scored",
        "goals_against_per_match": "conceded",
        "first_half_goals_for_per_match": "halftime_for",
        "first_half_goals_against_per_match": "halftime_against",
        "xg_for_per_match": "xg_for",
        "xg_against_per_match": "xg_against",
        "goals_minus_xg_per_match": "goals_minus_xg",
        "xa_for_per_match": "xa_for",
        "xa_against_per_match": "xa_against",
        "corners_for_per_match": "corners_for",
        "corners_against_per_match": "corners_against",
        "shots_for_per_match": "shots_for",
        "shots_against_per_match": "shots_against",
        "shots_on_target_for_per_match": "shots_on_target_for",
        "shots_on_target_against_per_match": "shots_on_target_against",
        "possession_for_percent": "possession_for",
        "possession_against_percent": "possession_against",
    }
    values: dict[str, list[float]] = {key: [] for key in metric_keys.values()}
    wins = draws = losses = points = 0
    for match in matches:
        scored, conceded = (int(part) for part in match["score_for_against"].split("-"))
        values["scored"].append(float(scored))
        values["conceded"].append(float(conceded))
        if match["result"] == "G":
            wins += 1
            points += 3
        elif match["result"] == "B":
            draws += 1
            points += 1
        else:
            losses += 1
        halftime = match.get("halftime_goals")
        if halftime:
            values["halftime_for"].append(float(halftime["for"]))
            values["halftime_against"].append(float(halftime["against"]))
        for key in (
            "xg_for", "xg_against", "xa_for", "xa_against",
            "corners_for", "corners_against", "shots_for", "shots_against",
            "shots_on_target_for", "shots_on_target_against", "possession_for",
            "possession_against",
        ):
            if match.get(key) is not None:
                values[key].append(float(match[key]))
        if match.get("xg_for") is not None:
            values["goals_minus_xg"].append(
                float(scored) - float(match["xg_for"])
            )

    summary: dict[str, Any] = {
        "matches": len(matches),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points_per_match": points / len(matches) if matches else None,
    }
    for output_key, source_key in metric_keys.items():
        observations = values[source_key]
        summary[output_key] = (
            sum(observations) / len(observations) if observations else None
        )
        summary[f"{source_key}_sample_size"] = len(observations)
    return summary


def _days_since_latest_match(
    matches: list[dict[str, Any]], kickoff: pd.Timestamp
) -> int | None:
    """Return the age of the newest included match relative to kickoff."""
    if not matches or pd.isna(kickoff):
        return None
    latest = pd.to_datetime(matches[0].get("date"), utc=True, errors="coerce")
    if pd.isna(latest):
        return None
    return max(0, int((kickoff - latest).total_seconds() // 86400))


def _iddaa_odds_context(
    quote: dict[str, Any] | None,
    kickoff: pd.Timestamp | None = None,
) -> dict[str, Any] | None:
    """Keep only valid IdDaa outcome markets that can be compared to the model."""
    if not isinstance(quote, dict):
        return None
    payload = quote.get("odds")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return None
    if not isinstance(payload, dict) or payload.get("source") != "iddaa.com":
        return None
    def normalize(value: Any) -> str:
        decomposed = unicodedata.normalize("NFKD", str(value or "").casefold())
        return "".join(char for char in decomposed if not unicodedata.combining(char)).replace("ı", "i")

    markets = []
    ignored_market_count = 0
    for market in payload.get("markets", []):
        if not isinstance(market, dict):
            continue
        name = str(market.get("market_name") or "")
        category = full_time_market(market)
        market_id = str(market.get("market_id") or "")
        sport_type = str(market.get("sport_type") or "")
        raw_selections = market.get("selections", [])
        selection_names = {
            normalize(item.get("name") or item.get("id"))
            for item in raw_selections
            if isinstance(item, dict)
        }
        if category == "btts" and selection_names in ({"var", "yok"}, {"evet", "hayir"}, {"yes", "no"}):
            kind = "both_teams_to_score"
        elif category in {"home_goals", "away_goals", "total_goals"} and selection_names in (
            {"alt", "ust"}, {"under", "over"}
        ):
            kind = "total_goals" if category == "total_goals" else "team_goals"
        elif category == "result" and selection_names in ({"1", "0", "2"}, {"1", "x", "2"}):
            kind = "result"
        else:
            ignored_market_count += 1
            continue

        selections = []
        for selection in market.get("selections", []):
            if not isinstance(selection, dict):
                continue
            try:
                odd_value = selection.get("odds")
                if odd_value is None:
                    odd_value = selection.get("display_odds")
                odd = float(odd_value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(odd) or odd <= 1:
                continue
            selections.append({
                "name": str(selection.get("name") or selection.get("id") or "Seçim"),
                "odds": odd,
                "raw_implied_probability": 1 / odd,
            })
        if len(selections) != (3 if kind == "result" else 2):
            continue
        implied_total = sum(item["raw_implied_probability"] for item in selections)
        for item in selections:
            item["no_vig_market_probability"] = item["raw_implied_probability"] / implied_total
        markets.append({
            "kind": kind,
            "name": name or f"Market {market_id}",
            "market_id": market_id,
            "sport_type": sport_type,
            "line": market.get("line"),
            "overround": implied_total - 1,
            "selections": selections,
        })

    captured = pd.to_datetime(quote.get("captured_at"), utc=True, errors="coerce")
    hours_before_kickoff = None
    quote_age_hours = None
    if not pd.isna(captured):
        quote_age_hours = round(
            max(0.0, (pd.Timestamp.now(tz="UTC") - captured).total_seconds() / 3600), 2
        )
    if kickoff is not None and not pd.isna(kickoff) and not pd.isna(captured):
        hours_before_kickoff = round((kickoff - captured).total_seconds() / 3600, 2)
    return {
        "source": "IdDaa",
        "event_id": payload.get("event_id"),
        "event_home_team": payload.get("home_team"),
        "event_away_team": payload.get("away_team"),
        "captured_at": quote.get("captured_at"),
        "source_updated_at": quote.get("source_updated_at"),
        "quote_age_hours": quote_age_hours,
        "hours_before_kickoff": hours_before_kickoff,
        "markets": markets,
        "ignored_unmodeled_market_count": ignored_market_count,
    }


def _model_markets(forecast: dict[str, Any], home: str, away: str) -> dict[str, float]:
    matrix = forecast.get("score_matrix") or []

    def chance(predicate: Any) -> float:
        return sum(
            float(probability)
            for home_goals, line in enumerate(matrix)
            for away_goals, probability in enumerate(line)
            if predicate(home_goals, away_goals)
        )

    markets = {
        "1X": chance(lambda h, a: h >= a),
        "X2": chance(lambda h, a: a >= h),
        "12": chance(lambda h, a: h != a),
        f"Maç sonucu 1 · {home}": float(forecast["home_win"]),
        "Beraberlik": float(forecast["draw"]),
        f"Maç sonucu 2 · {away}": float(forecast["away_win"]),
        "0,5 gol üst": chance(lambda h, a: h + a >= 1),
        "0,5 gol alt": chance(lambda h, a: h + a == 0),
        "1,5 gol üst": chance(lambda h, a: h + a >= 2),
        "1,5 gol alt": chance(lambda h, a: h + a <= 1),
        "2,5 gol üst": chance(lambda h, a: h + a >= 3),
        "2,5 gol alt": chance(lambda h, a: h + a <= 2),
        "3,5 gol üst": chance(lambda h, a: h + a >= 4),
        "3,5 gol alt": chance(lambda h, a: h + a <= 3),
        "4,5 gol üst": chance(lambda h, a: h + a >= 5),
        "4,5 gol alt": chance(lambda h, a: h + a <= 4),
        "Karşılıklı gol · Var": float(forecast["btts"]),
        "Karşılıklı gol · Yok": 1.0 - float(forecast["btts"]),
        f"{home} 0,5 gol üst": chance(lambda h, a: h >= 1),
        f"{home} 0,5 gol alt": chance(lambda h, a: h == 0),
        f"{home} 1,5 gol üst": chance(lambda h, a: h >= 2),
        f"{home} 1,5 gol alt": chance(lambda h, a: h <= 1),
        f"{home} 2,5 gol üst": chance(lambda h, a: h >= 3),
        f"{away} 0,5 gol üst": chance(lambda h, a: a >= 1),
        f"{away} 0,5 gol alt": chance(lambda h, a: a == 0),
        f"{away} 1,5 gol üst": chance(lambda h, a: a >= 2),
        f"{away} 1,5 gol alt": chance(lambda h, a: a <= 1),
        f"{away} 2,5 gol üst": chance(lambda h, a: a >= 3),
        f"{home} kazanır ve KG Yok": chance(lambda h, a: h > a and a == 0),
        f"{away} kazanır ve KG Yok": chance(lambda h, a: a > h and h == 0),
        f"{home} kazanır ve 2,5 üst": chance(lambda h, a: h > a and h + a >= 3),
        f"{away} kazanır ve 2,5 üst": chance(lambda h, a: a > h and h + a >= 3),
    }
    scorelines = sorted(
        (
            (float(probability), home_goals, away_goals)
            for home_goals, score_row in enumerate(matrix)
            for away_goals, probability in enumerate(score_row)
        ),
        reverse=True,
    )[:5]
    for probability, home_goals, away_goals in scorelines:
        markets[f"Tam skor {home_goals}-{away_goals}"] = probability
    return markets


def _historical_model_evaluation(forecast: dict[str, Any]) -> dict[str, Any]:
    """Expose held-out model quality separately from this fixture's forecast."""
    market_metrics = forecast.get("tuning_market_metrics") or {}
    return {
        "held_out_matches": int(forecast.get("tuning_matches") or 0),
        "result_log_loss": _optional_number(forecast.get("tuning_log_loss")),
        "baseline_result_log_loss": _optional_number(
            forecast.get("tuning_baseline_log_loss")
        ),
        "markets": {
            key: {
                "sample_size": int(value.get("sample_size") or 0),
                "log_loss": _optional_number(value.get("model_log_loss")),
                "baseline_log_loss": _optional_number(value.get("baseline_log_loss")),
                "brier_score": _optional_number(value.get("model_brier_score")),
                "baseline_brier_score": _optional_number(
                    value.get("baseline_brier_score")
                ),
                "calibration_error": _optional_number(
                    value.get("model_calibration_error")
                ),
            }
            for key, value in market_metrics.items()
            if isinstance(value, dict)
        },
    }


def _score_distribution_summary(forecast: dict[str, Any]) -> dict[str, Any]:
    matrix = forecast.get("score_matrix") or []
    scores = sorted(
        (
            (float(probability), home_goals, away_goals)
            for home_goals, score_row in enumerate(matrix)
            for away_goals, probability in enumerate(score_row)
        ),
        reverse=True,
    )
    top_three = scores[:3]
    result_probs = {
        "home_win": float(forecast["home_win"]),
        "draw": float(forecast["draw"]),
        "away_win": float(forecast["away_win"]),
    }
    ranked_results = sorted(result_probs.items(), key=lambda item: item[1], reverse=True)
    # Normalized entropy describes how evenly the model spreads its 1X2 mass.
    # It is a property of this forecast, not a calibrated confidence score.
    probability_total = sum(max(0.0, value) for value in result_probs.values())
    normalized_entropy = None
    if probability_total > 0:
        normalized_entropy = -sum(
            (value / probability_total) * math.log(value / probability_total)
            for value in result_probs.values()
            if value > 0
        ) / math.log(3)
    return {
        "top_exact_scores": [
            {"score": f"{home_goals}-{away_goals}", "probability": probability}
            for probability, home_goals, away_goals in scores[:5]
        ],
        "top_three_exact_score_mass": sum(item[0] for item in top_three),
        "most_likely_result": ranked_results[0][0],
        "most_likely_result_probability": ranked_results[0][1],
        "result_probability_gap": ranked_results[0][1] - ranked_results[1][1],
        "normalized_1x2_entropy": normalized_entropy,
    }


def _period_forecast_context(
    forecasts: dict[str, Any] | None,
    home: str,
    away: str,
) -> dict[str, Any]:
    periods: dict[str, Any] = {}
    for key, label in (("1", "first_half"), ("2", "second_half")):
        forecast = (forecasts or {}).get(key)
        if not isinstance(forecast, dict):
            periods[label] = None
            continue
        matrix = forecast.get("score_matrix") or []
        scores = sorted(
            (
                (float(probability), home_goals, away_goals)
                for home_goals, score_row in enumerate(matrix)
                for away_goals, probability in enumerate(score_row)
            ),
            reverse=True,
        )
        periods[label] = {
            "expected_goals": {
                home: float(forecast["expected_home"]),
                away: float(forecast["expected_away"]),
            },
            "probabilities": {
                "home_win": float(forecast["home_win"]),
                "draw": float(forecast["draw"]),
                "away_win": float(forecast["away_win"]),
                "both_teams_to_score": float(forecast["btts"]),
            },
            "history_matches": int(forecast.get("history_count", 0)),
            "home_recent_sample": int(forecast.get("home_sample", 0)),
            "away_recent_sample": int(forecast.get("away_sample", 0)),
            "most_likely_score": (
                f"{scores[0][1]}-{scores[0][2]}" if scores else None
            ),
            "most_likely_score_probability": scores[0][0] if scores else None,
        }
    return periods


def _compare_team_summaries(
    home: dict[str, Any], away: dict[str, Any]
) -> dict[str, Any]:
    comparisons = (
        ("points_per_match", "recent_points_per_match_gap"),
        ("goals_for_per_match", "recent_goals_for_per_match_gap"),
        ("goals_against_per_match", "recent_goals_against_per_match_gap"),
        ("xg_for_per_match", "recent_xg_for_per_match_gap"),
        ("goals_minus_xg_per_match", "recent_goals_minus_xg_gap"),
        ("shots_for_per_match", "recent_shots_for_per_match_gap"),
        ("shots_on_target_for_per_match", "recent_shots_on_target_for_per_match_gap"),
        ("possession_for_percent", "recent_possession_for_gap"),
    )
    result: dict[str, Any] = {}
    for metric, label in comparisons:
        home_value = _optional_number(home.get(metric))
        away_value = _optional_number(away.get(metric))
        result[label] = {
            "home": home_value,
            "away": away_value,
            "home_minus_away": (
                home_value - away_value
                if home_value is not None and away_value is not None
                else None
            ),
            "home_sample_size": int(home.get("matches") or 0)
            if metric in {
                "points_per_match",
                "goals_for_per_match",
                "goals_against_per_match",
            }
            else int(home.get(f"{metric.removesuffix('_per_match')}_sample_size") or 0),
            "away_sample_size": int(away.get("matches") or 0)
            if metric in {
                "points_per_match",
                "goals_for_per_match",
                "goals_against_per_match",
            }
            else int(away.get(f"{metric.removesuffix('_per_match')}_sample_size") or 0),
        }
    return result


def _recent_team_trend(matches: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare the latest three results with the preceding two, when available."""
    if len(matches) < 5:
        return {"available": False, "matches": len(matches)}
    recent = _summarize_recent_team_matches(matches[:3])
    earlier = _summarize_recent_team_matches(matches[3:5])
    metrics = (
        "points_per_match",
        "goals_for_per_match",
        "goals_against_per_match",
        "xg_for_per_match",
        "xg_against_per_match",
    )
    sample_keys = {
        "points_per_match": "matches",
        "goals_for_per_match": "scored_sample_size",
        "goals_against_per_match": "conceded_sample_size",
        "xg_for_per_match": "xg_for_sample_size",
        "xg_against_per_match": "xg_against_sample_size",
    }
    changes = {}
    for metric in metrics:
        recent_value = _optional_number(recent.get(metric))
        earlier_value = _optional_number(earlier.get(metric))
        changes[metric] = {
            "recent_minus_earlier": (
                recent_value - earlier_value
                if recent_value is not None and earlier_value is not None
                else None
            ),
            "recent_sample_size": int(recent.get(sample_keys[metric]) or 0),
            "earlier_sample_size": int(earlier.get(sample_keys[metric]) or 0),
        }
    return {
        "available": True,
        "recent_window": recent,
        "earlier_window": earlier,
        "changes": changes,
    }


def confirmed_lineup_context(row: dict[str, Any]) -> dict[str, Any] | None:
    records = row.get("fixture_lineups") or []
    if isinstance(records, str):
        try:
            records = json.loads(records)
        except json.JSONDecodeError:
            return None
    if not isinstance(records, list):
        return None
    kickoff = pd.to_datetime(row.get("kickoff") or row.get("match_date"), utc=True, errors="coerce")
    if pd.isna(kickoff):
        return None
    team_names = {
        int(row["home_team_id"]): str(row.get("home_name") or "Ev sahibi"),
        int(row["away_team_id"]): str(row.get("away_name") or "Deplasman"),
    }
    available = []
    for lineup in records:
        if not isinstance(lineup, dict):
            continue
        try:
            team_id = int(lineup["team_id"])
            confirmed_at = pd.to_datetime(lineup.get("confirmed_at"), utc=True, errors="coerce")
        except (KeyError, TypeError, ValueError):
            continue
        if team_id not in team_names or pd.isna(confirmed_at) or confirmed_at >= kickoff:
            continue
        starters = lineup.get("starters") or []
        substitutes = lineup.get("substitutes") or []
        if isinstance(starters, str):
            try:
                starters = json.loads(starters)
            except json.JSONDecodeError:
                starters = []
        if isinstance(substitutes, str):
            try:
                substitutes = json.loads(substitutes)
            except json.JSONDecodeError:
                substitutes = []
        available.append(
            {
                "team": team_names[team_id],
                "formation": lineup.get("formation"),
                "coach": lineup.get("coach_name"),
                "starters": starters[:20] if isinstance(starters, list) else [],
                "substitutes": substitutes[:20] if isinstance(substitutes, list) else [],
                "confirmed_at": confirmed_at.isoformat(),
            }
        )
    return {"source": "fixture_lineups", "teams": available} if available else None


def previous_match_ids_for_fixture(
    row: dict[str, Any], history: pd.DataFrame
) -> dict[int, int]:
    """Return each side's latest completed fixture ID before kickoff, any league."""
    if history.empty:
        return {}
    kickoff = pd.to_datetime(
        row.get("kickoff") or row.get("match_date"), utc=True, errors="coerce"
    )
    if pd.isna(kickoff):
        return {}
    result: dict[int, int] = {}
    for team_key in ("home_team_id", "away_team_id"):
        try:
            team_id = int(row[team_key])
        except (KeyError, TypeError, ValueError):
            continue
        sample = history[
            (pd.to_datetime(history["match_date"], utc=True, errors="coerce") < kickoff)
            & (
                (pd.to_numeric(history["home_team_id"], errors="coerce") == team_id)
                | (pd.to_numeric(history["away_team_id"], errors="coerce") == team_id)
            )
        ].sort_values(["match_date", "id"], ascending=False)
        if not sample.empty:
            try:
                result[team_id] = int(sample.iloc[0]["id"])
            except (KeyError, TypeError, ValueError):
                continue
    return result


def previous_lineup_context(
    row: dict[str, Any], *, include_confirmed: bool = False
) -> dict[str, Any] | None:
    """Project likely starters/bench from each team's own immediately prior match."""
    records = row.get("previous_fixture_lineups") or []
    if isinstance(records, str):
        try:
            records = json.loads(records)
        except json.JSONDecodeError:
            return None
    if not isinstance(records, list):
        return None
    kickoff = pd.to_datetime(
        row.get("kickoff") or row.get("match_date"), utc=True, errors="coerce"
    )
    if pd.isna(kickoff):
        return None
    team_names = {
        int(row["home_team_id"]): str(row.get("home_name") or "Ev sahibi"),
        int(row["away_team_id"]): str(row.get("away_name") or "Deplasman"),
    }
    completed = confirmed_lineup_context(row)
    confirmed_teams = {
        str(item["team"]) for item in (completed or {}).get("teams", [])
    }
    selected: dict[int, tuple[pd.Timestamp, dict[str, Any]]] = {}
    for lineup in records:
        if not isinstance(lineup, dict):
            continue
        try:
            team_id = int(lineup["team_id"])
            previous_kickoff = pd.to_datetime(
                lineup.get("previous_match_date"), utc=True, errors="coerce"
            )
        except (KeyError, TypeError, ValueError):
            continue
        if (
            team_id not in team_names
            or (not include_confirmed and team_names[team_id] in confirmed_teams)
            or pd.isna(previous_kickoff)
            or previous_kickoff >= kickoff
        ):
            continue
        starters = lineup.get("starters") or []
        substitutes = lineup.get("substitutes") or []
        if isinstance(starters, str):
            try:
                starters = json.loads(starters)
            except json.JSONDecodeError:
                starters = []
        if isinstance(substitutes, str):
            try:
                substitutes = json.loads(substitutes)
            except json.JSONDecodeError:
                substitutes = []
        if not isinstance(starters, list) or len(starters) < 11:
            continue
        prior = selected.get(team_id)
        if prior is None or previous_kickoff > prior[0]:
            selected[team_id] = (previous_kickoff, lineup | {
                "starters": starters,
                "substitutes": substitutes if isinstance(substitutes, list) else [],
            })
    if not selected:
        return None
    teams = []
    for team_id, (previous_kickoff, lineup) in selected.items():
        teams.append(
            {
                "team": team_names[team_id],
                "formation": lineup.get("formation"),
                "coach": lineup.get("coach_name"),
                "starters": lineup["starters"][:20],
                "substitutes": lineup["substitutes"][:30],
                "previous_match_id": int(lineup["match_id"]),
                "previous_match_date": previous_kickoff.isoformat(),
                "previous_competition": lineup.get("previous_competition"),
            }
        )
    return {"source": "previous_match_projection", "teams": teams}


def build_match_analysis_context(
    row: dict[str, Any], history: pd.DataFrame, forecast: dict[str, Any],
    half_forecasts: dict[str, Any] | None = None,
    commentary_quality_feedback: dict[str, Any] | None = None,
    odds_quote: dict[str, Any] | None = None,
) -> dict[str, Any]:
    home = str(row.get("home_name") or "Ev sahibi")
    away = str(row.get("away_name") or "Deplasman")
    kickoff = pd.to_datetime(row.get("kickoff"), utc=True, errors="coerce")
    league_id = int(row["league_id"])
    home_id = int(row["home_team_id"])
    away_id = int(row["away_team_id"])
    home_recent = (
        _recent_team_scores(history, home_id, kickoff, league_id)
        if not pd.isna(kickoff) else []
    )
    away_recent = (
        _recent_team_scores(history, away_id, kickoff, league_id)
        if not pd.isna(kickoff) else []
    )
    home_venue_recent = (
        _recent_team_scores(history, home_id, kickoff, league_id, venue_filter="home")
        if not pd.isna(kickoff) else []
    )
    away_venue_recent = (
        _recent_team_scores(history, away_id, kickoff, league_id, venue_filter="away")
        if not pd.isna(kickoff) else []
    )
    home_summary = _summarize_recent_team_matches(home_recent)
    away_summary = _summarize_recent_team_matches(away_recent)
    home_venue_summary = _summarize_recent_team_matches(home_venue_recent)
    away_venue_summary = _summarize_recent_team_matches(away_venue_recent)
    return _without_empty_context({
        "match": {
            "home": home,
            "away": away,
            "competition": str(row.get("league_label") or row.get("league_name") or ""),
            "kickoff": kickoff.isoformat() if not pd.isna(kickoff) else None,
            "venue": str(row.get("venue") or "Bilinmiyor"),
            "status": row.get("status"),
        },
        "iddaa_odds": _iddaa_odds_context(odds_quote, kickoff),
        "model": {
            "method": "Independent Poisson model based on league and recent team scores",
            "most_likely_score": str(forecast["most_likely_score"]),
            "expected_goals": {
                home: float(forecast["expected_home"]),
                away: float(forecast["expected_away"]),
            },
            "probabilities": {
                "home_win": float(forecast["home_win"]),
                "draw": float(forecast["draw"]),
                "away_win": float(forecast["away_win"]),
                "over_2_5": float(forecast["over_2_5"]),
                "both_teams_to_score": float(forecast["btts"]),
            },
            "score_distribution": _score_distribution_summary(forecast),
            "period_forecasts": _period_forecast_context(
                half_forecasts, home, away
            ),
            "candidate_markets": _model_markets(forecast, home, away),
            "league_history_matches": int(forecast.get("history_count", 0)),
            "historical_model_evaluation": _historical_model_evaluation(forecast),
            "home_recent_summary": home_summary,
            "away_recent_summary": away_summary,
            "home_recent_trend": _recent_team_trend(home_recent),
            "away_recent_trend": _recent_team_trend(away_recent),
            "home_venue_summary": home_venue_summary,
            "away_venue_summary": away_venue_summary,
            "recent_form_comparisons": _compare_team_summaries(
                home_summary, away_summary
            ),
            "venue_form_comparisons": _compare_team_summaries(
                home_venue_summary, away_venue_summary
            ),
            "expected_goals_comparison": {
                "home": float(forecast["expected_home"]),
                "away": float(forecast["expected_away"]),
                "home_minus_away": float(forecast["expected_home"])
                - float(forecast["expected_away"]),
                "total": float(forecast["expected_home"])
                + float(forecast["expected_away"]),
            },
            "home_recent_matches": home_recent,
            "away_recent_matches": away_recent,
            "recent_data_recency_days": {
                "home": _days_since_latest_match(home_recent, kickoff),
                "away": _days_since_latest_match(away_recent, kickoff),
            },
        },
        "confirmed_lineups": confirmed_lineup_context(row),
        "likely_lineups_from_previous_match": previous_lineup_context(row),
        "previous_match_lineup_reference": previous_lineup_context(
            row, include_confirmed=True
        ),
        "commentary_quality_feedback": commentary_quality_feedback,
        "available_lineup_or_injury_information": row.get("verified_team_news"),
    }) or {}


def build_compatible_match_analysis_context(
    row: dict[str, Any],
    history: pd.DataFrame,
    forecast: dict[str, Any],
    *,
    half_forecasts: dict[str, Any] | None = None,
    commentary_quality_feedback: dict[str, Any] | None = None,
    odds_quote: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build context across app instances whose imported helper may be stale.

    Streamlit can keep an imported module alive across a code refresh. Filter
    optional keyword arguments against the active callable's signature so a
    newer caller does not fail when that module still has the previous version.
    """
    supported = inspect.signature(build_match_analysis_context).parameters
    optional = {
        "half_forecasts": half_forecasts,
        "commentary_quality_feedback": commentary_quality_feedback,
        "odds_quote": odds_quote,
    }
    kwargs = {
        name: value
        for name, value in optional.items()
        if name in supported and value is not None
    }
    return build_match_analysis_context(row, history, forecast, **kwargs)


def generate_match_analysis(
    context: dict[str, Any], *, api_key: str, model: str = "gemini-3.8-flash",
    instructions_override: str | None = None, json_mode: bool = False,
    max_output_tokens: int = 65536,
    response_schema: dict[str, Any] | None = None,
    provider: str = "google",
    base_url: str | None = None,
    strict_json_schema: bool = False,
    reasoning_effort: str | None = None,
    extra_body: dict[str, Any] | None = None,
    request_timeout_seconds: int = 90,
) -> str:
    """Generate a Turkish analysis using only supplied match and model data."""
    if not api_key:
        raise MatchAnalysisAIError(f"{provider} API anahtarı yapılandırılmamış.")
    instructions = (
        "Bir futbol analisti gibi Türkçe yaz. Verilen JSON, maç ve model hakkında "
        "kullanılabilecek tek bilgi kaynağıdır. Oyuncu, sakatlık, diziliş, teknik "
        "direktör, canlı haber, oran veya form bilgisi uydurma. iddaa_odds doluysa "
        "yalnızca oradaki IdDaa oranlarını kullan; her oran kaydının captured_at zamanını "
        "quote_age_hours ve hours_before_kickoff değerlerini dikkate al; eski fiyatı "
        "güncelmiş gibi sunma. Verilmeyen market/oranı ekleme. "
        "no_vig_market_probability, aynı marketteki oranlardan marj çıkarılarak "
        "normalize edilmiş piyasa olasılığıdır; raw_implied_probability ise marjı içerir. "
        "Yalnızca aynı seçim yönü ve aynı gol çizgisi eşleşiyorsa piyasa olasılığı ile "
        "candidate_markets model olasılığını "
        "karşılaştır, farkı açıkça model-piyasa ayrışması olarak adlandır ve tek başına "
        "değerli bahis/fırsat ya da kazanç garantisi çıkarma. iddaa_odds null veya markets "
        "boşsa oran olmadığını belirt ve oran yorumu yapma. Veri eksikse bunu "
        "confirmed_lineups mevcut maçta API-Football'ın doğruladığı kadrodur; yalnızca "
        "buradaki kadroya kesinleşmiş de. likely_lineups_from_previous_match ise her takımın "
        "son maçındaki ilk 11 ve yedeklerden oluşturulmuş tahmini referanstır; bugünkü kadro "
        "olduğunu iddia etme, sakatlık/ceza/rotasyon nedeniyle değişebileceğini belirt. Mevcut "
        "maçta bir takımın kesin kadrosu yoksa önceki maç kadrosunu yalnız o takım için kullan. "
        "previous_match_lineup_reference her takımın son maçındaki kadrodur; mevcut kesin "
        "kadroyla aynı anda varsa ilk 11 değişikliklerini sayısal isim eşleşmesi olarak belirt, "
        "oyuncunun yokluğuna sakatlık veya ceza nedeni uydurma. "
        "confirmed_lineups alanında kayıt varsa yalnızca oradaki teknik direktör, "
        "diziliş ve oyuncu adlarını kesinleşmiş bilgi olarak kullan; iki kadro alanı da "
        "boşsa oyuncu kadrosu hakkında çıkarım yapma. Önceki maç bilgisi bugünkü sakatlık "
        "ve cezaları göstermez. "
        "commentary_quality_feedback en az beş kullanıcının son 30 günlük toplu yorumudur. "
        "Yalnızca issue_counts içindeki belirgin yazım/format eğilimlerini iyileştirmek için "
        "kullan; bunu maç verisi, takım bilgisi veya tahmin sinyali gibi sunma. Örnek sayısını "
        "göz önünde tut, tekil sorunları genelleme. Alan null ise geri bildirime göre uyarlama yapma. "
        "açıkça söyle. İstatistiksel olasılıkları kesinlik gibi sunma; verilen "
        "olasılıkları değiştirme. Taktik fikirleri veriyle desteklenen çıkarım veya "
        "koşullu senaryo olarak belirt. Takımın son maçlarında score_for_against "
        "takımın attığı-yediği goldür; G/B/M galibiyet/beraberlik/mağlubiyet demektir. "
        "home_recent_matches ve away_recent_matches geçmişte gözlenen maçları içerir; "
        "xG, xA, korner, şut, isabetli şut ve topa sahip olma değerleri yalnızca kaydı bulunan maçlar içindir, null değerleri "
        "tahmin etme. Özetlerdeki her *_sample_size ilgili ölçümün kaç maçtan geldiğini "
        "gösterir. Bu geçmiş xG değerlerini modelin beklenen gol tahminiyle karıştırma. "
        "Form yorumunu bu sayısal örneklere bağla; örneklem küçükse bunu belirt. "
        "recent_data_recency_days, son dahil edilen maçın bu maçın başlama tarihinden "
        "kaç gün önce olduğunu gösterir. Değer büyükse yakın dönem formu güncelmiş gibi "
        "sunma; verinin eski kaldığını açıkça belirt. Null ise gün farkı hesaplanamamıştır. "
        "Mümkün olduğunda form bölümünde son maçların G/B/M sayısını ve maç başı puanı; "
        "hücum-savunma bölümünde atılan/yenen gol ortalamasını ve mevcutsa xG farkını "
        "sayılarıyla kullan. Bir çıkarımın dayandığı ölçümün örnek sayısı azsa kesin "
        "dille yazma. xG, xA, korner, şut, isabetli şut ve topa sahip olma tek başına "
        "pres veya diziliş kanıtı değildir. Şut verisi hücum hacmini, isabetli şutlar "
        "kaleyi bulan denemeleri; possession ise yalnızca ölçülen maçlardaki topa sahip "
        "olma payını gösterir. Bu ölçümleri ve örnek sayılarını açıkça ayır. "
        "home_venue_summary ev sahibinin son iç saha, away_venue_summary deplasmanın "
        "son dış saha maçlarını özetler. Örnek sayısını mutlaka dikkate al; üçten azsa "
        "bu saha ayrımını güçlü form kanıtı sayma. goals_minus_xg pozitifse goller xG'yi "
        "aşmış, negatifse altında kalmıştır; küçük örneklemde bunu sürdürülebilir kalite "
        "diye sunma. "
        "score_distribution içindeki normalized_1x2_entropy, 1X2 olasılıklarının ne kadar "
        "dengeli dağıldığını 0-1 aralığında özetler; kalibre edilmiş güven puanı değildir. "
        "result_probability_gap en yüksek ve ikinci yüksek sonuç olasılığı farkıdır. "
        "Bu iki ölçümü, favorinin ne kadar belirgin olduğunu temkinli anlatmak için kullan; "
        "tek başına güven veya başarı olasılığı gibi sunma. "
        "score_distribution içindeki top_exact_scores tekil tam skor olasılıklarıdır; "
        "top_three_exact_score_mass ilk üç skorun toplamıdır. En olası tam skorun tek başına "
        "yüksek olasılıklı olduğunu varsayma. Geniş 1X2 ve gol marketleriyle tek skor "
        "olasılığını ayır; maç senaryolarını bu dağılım ve olasılık farkına göre kur. "
        "period_forecasts varsa first_half ve second_half ayrı dönem Poisson tahminleridir. "
        "Beklenen goller ve skor bu dönemde atılması beklenen gollerdir; second_half tam "
        "maç skoru veya devre arasından sonra kalan skor değildir. most_likely_score tekil "
        "dönem skorudur, kesin sonuç gibi sunma. history_matches ile home_recent_sample ve "
        "away_recent_sample değerlerini veri kapsamı olarak dikkate al. Bir dönem null ise "
        "o dönem için tahmin yoktur; geçmiş devre skorlarıyla karıştırma veya doldurma. "
        "Dakika veya erken gol gibi zamanlama iddiası üretme; model zamanlama tahmini yapmıyor. "
        "recent_form_comparisons ve venue_form_comparisons içindeki home_minus_away farkı "
        "ev sahibi eksi deplasmandır; null farkı hesaplama. En belirgin iki farklılaşan "
        "sayısal sinyali seçip takım isimleri ve örnek sayılarıyla açıkla. Her maçta aynı "
        "genel giriş ve klişe senaryoları tekrarlama; veri desteklemiyorsa favori veya oyun "
        "kontrolü iddiası kurma. "
        "home_recent_trend ve away_recent_trend varsa son 3 maç ile önceki 2 maçın "
        "değişimini gösterir. Yalnızca available true ise trendden söz et; örneklemler "
        "küçük olduğundan bunu kısa dönem sinyali diye nitele, kesin eğilim sayma. "
        "historical_model_evaluation bu maçın tahmini değil, ayrılmış geçmiş maçlarda "
        "yapılmış model kontrolüdür. Yalnızca held_out_matches en az 30 ise kısaca "
        "değin ve sonucu ön değerlendirme olarak nitele; örnek sayısını belirt, düşük "
        "log-loss/Brier değerinin daha iyi olduğunu unutma ve bu ölçümleri maç olasılığı "
        "gibi sunma. Bir market metriğini ancak kendi sample_size değeri en az 30 ise "
        "an; calibration_error daha düşükse tahmin olasılıkları geçmiş sıklıklarla daha "
        "uyumlu görünür, ancak bunu gelecekteki doğruluk garantisi sayma. Örnek azsa "
        "performans hükmü verme. "
        "Sade ve akıcı Türkçe kullan; aynı sayıyı farklı bölümlerde tekrarlama. "
        "Yalnızca şu dört Markdown başlığını, tam bu adlarla ve bu sırayla kullan: "
        "Özet; Form ve Oyun Profili; Öne Çıkan Senaryolar ve Pazarlar; "
        "Varyans ve Risk Notu. Özet 1-2 cümlede ana senaryoyu ve model tablosunu "
        "anlatsın. Form bölümünde son beş maçın G/B/M, puan ve gol verilerini; "
        "xG/xA, şut, isabetli şut, korner, topa sahip olma, saha ayrımı ve devre "
        "verilerinden yalnızca mevcut ve açıklayıcı olanları seç. Senaryolar bölümünde "
        "verilen en olası skorları ve MS/gol/KG olasılıklarını koru; varsa devre ve "
        "korner tahminlerini bağlamıyla ilişkilendir. Oran kıyasını yalnızca aynı "
        "market ve aynı çizgi için veri varsa yap. Risk bölümünde skor dağılımı, "
        "örneklem ve doğrulama sınırlarını kısaca açıkla. Modelin skor ve olasılıklarını "
        "asla değiştirme. Önceki maç kadrosunu bugünün kesin ilk 11'i gibi sunma. "
        "Boş verilerden söz etme, veri uydurma, başlıklar arasında tekrar yapma. "
        "Kesinlik veya bahis garantisi verme; giriş ve kapanış cümlesi ekleme. "
        "AI seçimlerini analysis metnine tekrar yazma; bunlar risk_selections alanında "
        "ayrı gösterilir. Sadece candidate_markets içindeki tam adları seç; low ve "
        "medium gruplarına farklı market türlerinden birer kısa gerekçeli seçim yaz. "
        "Her maçta analysis ve risk_selections alanları zorunludur; çıktı yalnızca "
        'istenen JSON nesnesi olsun: {"matches":[{"match_id":123,'
        '"risk_selections":{"low":[{"market":"...","reason":"..."}],'
        '"medium":[{"market":"...","reason":"..."}]},"analysis":"..."}]}.'
    )
    if instructions_override:
        instructions = instructions_override
    if provider != "google":
        if not base_url:
            raise MatchAnalysisAIError(f"{provider} API adresi yapılandırılmamış.")
        compatible_url = f"{base_url.rstrip('/')}/chat/completions"
        compatible_body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": instructions},
                {
                    "role": "user",
                    "content": json.dumps(context, ensure_ascii=False, separators=(",", ":")),
                },
            ],
            "temperature": 0.4,
            "max_tokens": min(max_output_tokens, 8192),
        }
        if reasoning_effort:
            compatible_body["reasoning_effort"] = reasoning_effort
        if json_mode:
            if strict_json_schema and response_schema:
                def openai_schema(value: Any) -> Any:
                    if isinstance(value, list):
                        return [openai_schema(item) for item in value]
                    if not isinstance(value, dict):
                        return value
                    converted = {key: openai_schema(item) for key, item in value.items()}
                    if isinstance(converted.get("type"), str):
                        converted["type"] = converted["type"].lower()
                    if converted.get("type") == "object":
                        converted["additionalProperties"] = False
                    return converted

                compatible_body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "match_analysis_packages",
                        "strict": True,
                        "schema": openai_schema(response_schema),
                    },
                }
            else:
                compatible_body["response_format"] = {"type": "json_object"}
        if extra_body:
            compatible_body.update(extra_body)
        try:
            for attempt in range(2):
                compatible_response = requests.post(
                    compatible_url,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=compatible_body,
                    # Keep connection establishment bounded while allowing the
                    # provider's model generation its configured read window.
                    timeout=(10, request_timeout_seconds),
                )
                if compatible_response.status_code != 429 or attempt:
                    break
                retry_after = compatible_response.headers.get("Retry-After", "")
                if not retry_after:
                    retry_match = re.search(
                        r"try again in ([0-9]+(?:\.[0-9]+)?)(ms|s)",
                        compatible_response.text,
                        flags=re.IGNORECASE,
                    )
                    if retry_match:
                        retry_after = retry_match.group(1) + retry_match.group(2)
                try:
                    retry_text = retry_after.strip().lower()
                    retry_seconds = (
                        float(retry_text[:-2]) / 1000
                        if retry_text.endswith("ms")
                        else float(retry_text.rstrip("s"))
                    )
                    time.sleep(min(max(retry_seconds, 0.1), 60.0))
                except ValueError:
                    time.sleep(1)
        except requests.RequestException as exc:
            raise MatchAnalysisAIError(
                f"{provider} API bağlantısı kurulamadı ({type(exc).__name__})."
            ) from exc
        if not compatible_response.ok:
            if base_url.rstrip("/") == NVIDIA_API_URL:
                # NIM error bodies may include private account and function IDs.
                hint = " Model bu hesapta bulunamadı." if compatible_response.status_code == 404 else ""
                raise MatchAnalysisAIError(
                    f"NVIDIA NIM isteği başarısız oldu (HTTP {compatible_response.status_code}).{hint}"
                )
            try:
                error_body = compatible_response.json()
                error_data = error_body.get("error", {}) if isinstance(error_body, dict) else {}
                diagnostic = (
                    error_data.get("message", "")
                    if isinstance(error_data, dict)
                    else str(error_data)
                )
                failed_generation = (
                    error_data.get("failed_generation", "")
                    if isinstance(error_data, dict)
                    else ""
                )
            except (ValueError, AttributeError):
                diagnostic = compatible_response.text[:300]
                failed_generation = ""
            if not diagnostic:
                diagnostic = compatible_response.text[:300]
            diagnostic = str(diagnostic).strip()[:300]
            if failed_generation:
                failed_generation_summary = re.sub(
                    r"\s+", " ", str(failed_generation)
                ).strip()[:180]
                diagnostic = (
                    f"{diagnostic}; failed_generation={failed_generation_summary}"
                )[:500]
            suffix = f": {diagnostic}" if diagnostic else ""
            raise MatchAnalysisAIError(
                f"{provider} API isteği başarısız oldu "
                f"(HTTP {compatible_response.status_code}){suffix}"
            )
        try:
            compatible_payload = compatible_response.json()
            choices = compatible_payload.get("choices") or []
            choice = choices[0]
            message = choice.get("message", {})
            output = str(message.get("content") or "").strip()
            finish_reason = str(choice.get("finish_reason") or "unknown")
        except (ValueError, AttributeError, IndexError, TypeError) as exc:
            raise MatchAnalysisAIError(f"{provider} API yanıtı okunamadı.") from exc
        if finish_reason == "length":
            usage = compatible_payload.get("usage") or {}
            completion_tokens = (
                usage.get("completion_tokens") if isinstance(usage, dict) else None
            )
            raise MatchAnalysisAIError(
                f"{provider} çıktıyı token sınırında kesti "
                f"(completion_tokens={completion_tokens})."
            )
        if not output:
            usage = compatible_payload.get("usage") or {}
            completion_tokens = (
                usage.get("completion_tokens") if isinstance(usage, dict) else None
            )
            finish_reason = str(choice.get("finish_reason") or "unknown")
            reasoning_present = bool(message.get("reasoning_content"))
            response_id = str(compatible_payload.get("id") or "unknown")[:80]
            raise MatchAnalysisAIError(
                f"{provider} boş bir analiz döndürdü "
                f"(finish_reason={finish_reason[:40]}, "
                f"completion_tokens={completion_tokens}, "
                f"reasoning_content_present={reasoning_present}, "
                f"response_id={response_id})."
            )
        return output
    request_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    )
    request_headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    request_body = {
        "system_instruction": {"parts": [{"text": instructions}]},
        "contents": [{
            "role": "user",
            "parts": [{
                "text": json.dumps(context, ensure_ascii=False, separators=(",", ":"))
            }],
        }],
        "generationConfig": {
            "maxOutputTokens": max_output_tokens,
            "temperature": 0.7,
            **(
                {"thinkingConfig": {"thinkingLevel": "LOW"}}
                if model.startswith("gemini-3.")
                else {}
            ),
            **({"responseMimeType": "application/json"} if json_mode else {}),
            **({"responseSchema": response_schema} if response_schema else {}),
        },
    }
    try:
        for attempt in range(4):
            response = requests.post(
                request_url,
                headers=request_headers,
                json=request_body,
                timeout=min(request_timeout_seconds, 60),
            )
            if response.status_code not in {429, 503} or attempt == 3:
                break
            # A single retry is enough for a transient overload. Repeating a
            # long batch several times can burn the project's daily request
            # quota before the remaining fixtures get a chance to run.
            if response.status_code == 503 and (
                attempt >= 1 or model == "gemini-3.5-flash-lite"
            ):
                break
            retryable_429 = False
            minute_quota = False
            retry_after = response.headers.get("Retry-After", "")
            retry_delay = ""
            if response.status_code == 429:
                try:
                    error_details = response.json().get("error", {}).get("details", [])
                except (ValueError, AttributeError):
                    error_details = []
                quota_ids = [
                    str(item.get("quotaId", ""))
                    for item in error_details
                    if isinstance(item, dict)
                ]
                retry_delays = [
                    str(item.get("retryDelay", ""))
                    for item in error_details
                    if isinstance(item, dict) and item.get("retryDelay")
                ]
                retry_delay = retry_delays[0] if retry_delays else ""
                daily_quota = any("PerDay" in quota_id for quota_id in quota_ids)
                minute_quota = any(
                    "PerMinute" in quota_id for quota_id in quota_ids
                )
                retryable_429 = not daily_quota and minute_quota
                if not retryable_429:
                    break
                if minute_quota and attempt >= 1:
                    break
            delay_value = retry_after or retry_delay
            if not delay_value:
                retry_info = re.search(
                    r"retry in ([0-9]+(?:\.[0-9]+)?)s",
                    response.text,
                    flags=re.IGNORECASE,
                )
                delay_value = retry_info.group(1) if retry_info else ""
            try:
                delay = min(max(float(delay_value.rstrip("s")), 1.0), 60.0)
            except ValueError:
                delay = (
                    60.0
                    if response.status_code == 429 and minute_quota
                    else min(5.0 * (2**attempt), 30.0)
                )
            time.sleep(delay)
    except requests.RequestException as exc:
        if model != "gemini-3.5-flash-lite":
            return generate_match_analysis(
                context, api_key=api_key, model="gemini-3.5-flash-lite",
                instructions_override=instructions_override, json_mode=json_mode,
                max_output_tokens=max_output_tokens, response_schema=response_schema,
            )
        raise MatchAnalysisAIError("Google Gemini API bağlantısı kurulamadı.") from exc
    if not response.ok:
        # Google returns a structured reason (for example, model not found or
        # API not enabled). Include that safe diagnostic so configuration
        # errors can be fixed without exposing request headers or the API key.
        try:
            error_payload = response.json().get("error", {})
            detail = str(error_payload.get("message", "")).strip()
            status = str(error_payload.get("status", "")).strip()
            detail_parts = [status, detail]
            for item in error_payload.get("details", []):
                if not isinstance(item, dict):
                    continue
                description = str(item.get("description", "")).strip()
                quota_id = str(item.get("quotaId", "")).strip()
                retry_delay = str(item.get("retryDelay", "")).strip()
                extra = "; ".join(
                    part for part in (description, quota_id, retry_delay) if part
                )
                if extra:
                    detail_parts.append(extra)
        except (ValueError, AttributeError):
            detail_parts = []
        if (
            response.status_code == 404
            and model != "gemini-3.8-flash"
            and "no longer available" in detail.lower()
        ):
            return generate_match_analysis(
                context, api_key=api_key, model="gemini-3.8-flash",
                instructions_override=instructions_override, json_mode=json_mode,
                max_output_tokens=max_output_tokens, response_schema=response_schema,
            )
        if response.status_code == 503 and model != "gemini-3.5-flash-lite":
            return generate_match_analysis(
                context, api_key=api_key, model="gemini-3.5-flash-lite",
                instructions_override=instructions_override, json_mode=json_mode,
                max_output_tokens=max_output_tokens, response_schema=response_schema,
            )
        diagnostic = ": ".join(part for part in detail_parts if part)
        if len(diagnostic) > 400:
            diagnostic = diagnostic[:397] + "..."
        suffix = f" — {diagnostic}" if diagnostic else ""
        raise MatchAnalysisAIError(
            f"Google Gemini API isteği başarısız oldu (HTTP {response.status_code}){suffix}"
        )
    try:
        payload = response.json()
        candidates = payload.get("candidates") or []
        finish_reason = candidates[0].get("finishReason") if candidates else None
        if finish_reason == "MAX_TOKENS":
            raise MatchAnalysisAIError(
                "Yapay zekâ yorumu çıktı sınırına takılıp yarıda kesildi. Yeniden deneyin."
            )
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        output = "\n".join(
            str(part.get("text", "")).strip() for part in parts if part.get("text")
        ).strip()
    except (ValueError, AttributeError) as exc:
        raise MatchAnalysisAIError("Google Gemini API yanıtı okunamadı.") from exc
    if not output:
        raise MatchAnalysisAIError("Google Gemini API boş bir analiz döndürdü.")
    if not json_mode and instructions_override is None:
        normalized_output = unicodedata.normalize("NFKD", output)
        normalized_output = "".join(
            char for char in normalized_output if not unicodedata.combining(char)
        ).lower().replace("ı", "i")
        required_sections = (
            "macin profili",
            "iki takimin form sinyalleri",
            "olasi oyun planlari ve eslesmeler",
            "macin kirilma noktalari",
            "farkli oyun senaryolari",
            "model olasiliklarina gore",
        )
        if not all(section in normalized_output for section in required_sections):
            raise MatchAnalysisAIError(
                "Yapay zekâ yorumu tüm bölümleri tamamlamadan durdu. Yeniden deneyin."
            )
    return output


def generate_match_risk_recommendations(
    context: dict[str, Any], *, api_key: str, model: str = "gemini-3.8-flash"
) -> dict[str, list[dict[str, Any]]]:
    """Ask Gemini to choose varied selections for two moderate risk profiles."""
    allowed = context.get("model", {}).get("candidate_markets", {})
    instructions = (
        "Türkçe futbol tahmin analisti olarak yalnızca verilen maç ve model JSON'una dayan. "
        "İki risk profili için seçim yap: low temkinli ve yüksek olasılıklı; medium dengeli "
        "ve orta olasılıklı. Yüksek riskli veya çok düşük olasılıklı seçim üretme. Yalnızca "
        "candidate_markets içindeki tam market adlarını kullan; olasılık uydurma veya değiştirme. "
        "Her profile farklı market türlerinden iki seçim ver, aynı türü profilde tekrar etme. "
        "İki profil arasında aynı marketi tekrarlama. Low seçimleri en az %60, medium seçimleri "
        "%30-%72 olasılık bandında olsun. Her seçim için maç verisine dayalı kısa Türkçe gerekçe ver. "
        "İstenen JSON: {\"low\":[{\"market\":\"market adı\",\"reason\":\"kısa gerekçe\"}],"
        "\"medium\":[{\"market\":\"market adı\",\"reason\":\"kısa gerekçe\"}]} ."
    )
    raw = generate_match_analysis(
        context, api_key=api_key, model=model,
        instructions_override=instructions, json_mode=True,
    )
    try:
        result = json.loads(raw)
    except ValueError as exc:
        raise MatchAnalysisAIError("Yapay zekâ risk seçimlerini yapılandırılmış biçimde döndürmedi.") from exc
    validated = _validate_risk_selections(result, allowed)
    if not any(validated.values()):
        raise MatchAnalysisAIError("Yapay zekâ geçerli risk seçimi döndürmedi.")
    return validated


def generate_match_ai_package(
    context: dict[str, Any], *, api_key: str, model: str = "gemini-3.8-flash"
) -> dict[str, Any]:
    """Generate the instant-display commentary and risk picks in one AI call."""
    instructions = (
        "Türkçe, maç özelinde ve yalnızca verilen JSON'a dayanarak analiz yaz. Oyuncu, sakatlık, "
        "diziliş veya haber uydurma; confirmed_lineups varsa yalnızca onu kesin kadro say. "
        "likely_lineups_from_previous_match her takımın önceki maç kadrosudur; mevcut maçın "
        "kesin kadrosu gibi sunma ve sakatlık, ceza veya rotasyonla değişebileceğini belirt. "
        "Kesin kadrosu bulunmayan taraf için bunu tahmini referans olarak kullan. "
        "previous_match_lineup_reference ve mevcut doğrulanmış ilk 11 birlikte varsa değişen "
        "isimleri yalnızca kadro farkı olarak belirt; sakatlık veya ceza çıkarımı yapma. "
        "commentary_quality_feedback varsa en az beş kullanıcının son 30 günlük toplu "
        "geri bildirimidir. Yalnızca yorumun açıklığını/genellik düzeyini geliştirmek için "
        "kullan; maç olgusu veya tahmin dayanağı sayma. Az sayıdaki etiketleri genelleme. "
        "Model olasılıklarını değiştirme, kesinlik veya kazanç garantisi iddiası kurma. "
        "Geçmiş maçlardaki xG, xA, korner, şut, isabetli şut, "
        "topa sahip olma ve devre skorları gözlenen "
        "verilerdir; null değerleri doldurma, özetlerdeki sample_size alanlarıyla veri kapsamını "
        "kontrol et ve geçmiş xG'yi model beklenen golünden ayrı tut. "
        "Form ve üretim yorumlarında mümkünse son maç G/B/M toplamını, maç başı puanı, "
        "gol ortalamasını ve mevcut xG ortalamasını somut rakamlarla belirt. Örneklem "
        "küçükse bunu söyle ve kesin konuşma. Şutlar hücum hacmini, isabetli şutlar kaleyi "
        "bulan denemeleri, possession yalnızca ölçülen maçların topa sahip olma oranını "
        "gösterir. Bu ölçülerden diziliş veya pres çıkarma; her taktik senaryonun veri dayanağını ve "
        "hangi koşulda gerçekleşeceğini açıkla; dayanak yoksa bunu varsayım olarak etiketle. "
        "home_venue_summary ev sahibinin iç saha, away_venue_summary deplasman formudur. "
        "matches sayısını kontrol et; üçten az maç varsa bu saha ayrımı sınırlıdır. "
        "goals_minus_xg gözlenen gol ile xG farkıdır, sürdürülebilir beceri kanıtı değildir; "
        "az örnekle kesin yorumlama. "
        "period_forecasts varsa first_half ve second_half ayrı dönem tahminleridir; "
        "second_half yalnızca ikinci devredeki golleri gösterir, tam maç skoru veya kalan "
        "skor değildir. history_matches ve takım örnek sayılarını dikkate al; null dönem "
        "tahmin yok demektir ve geçmiş devre skorlarıyla karıştırılmaz. "
        "score_distribution içindeki tam skor yüzdeleri tek tek skorların olasılığıdır; "
        "ilk sıradaki skor kesin veya yüksek olasılıklı demek değildir. Üç skorun toplam "
        "payını ve geniş maç sonucu/gol olasılıklarını ayır; senaryoları bunlara göre kur. "
        "Model dakika bazlı olmadığı için erken gol veya belirli dakika senaryosu uydurma. "
        "recent_form_comparisons ve venue_form_comparisons farkları ev sahibi eksi "
        "deplasmandır. Null veya yetersiz örnekli veriyi yorumlama. Her maçta en ayırt edici "
        "iki sinyali seçip isimler ve örnek sayılarıyla anlat; genel futbol klişelerini ve "
        "verinin desteklemediği favori/oyun kontrolü iddialarını kullanma. "
        "home_recent_trend ve away_recent_trend içindeki değişim son 3 maçı önceki 2 "
        "maçla karşılaştırır. available false ise trend çıkarma; true olsa bile küçük "
        "örneklem nedeniyle yalnızca kısa dönem işareti olarak aktar. "
        "historical_model_evaluation yalnızca ayrılmış geçmiş maçlardaki model performansıdır; "
        "held_out_matches 30'un altındaysa başarı kanıtı olarak kullanma. En az 30 maç varsa "
        "bunu ön değerlendirme olarak tanımla, sayıyı ve düşük log-loss/Brier'ın anlamını "
        "kısaca belirt; bu ölçümü bu maçın kazanma olasılığıyla karıştırma. "
        "Maçın profili, form sinyalleri, oyun planları/eşleşmeler, "
        "kırılma noktaları ve farklı maç senaryolarını içeren kısa ama anlamlı bir Markdown yorum "
        "oluştur. Ayrıca candidate_markets içinden tam adları seçerek iki risk grubuna ikişer tahmin "
        "öner: low temkinli ve yüksek olasılıklı; medium dengeli ve orta olasılıklı. Yüksek riskli "
        "seçim üretme. Seçimleri farklı market türlerinden yap, her biri için kısa gerekçe yaz. "
        "Aynı marketi gruplar arasında tekrar etme. "
        "Market adı veya olasılığı uydurma. Yalnızca şu JSON'u üret: {\"analysis\":\"Markdown metni\","
        "\"risk_selections\":{\"low\":[{\"market\":\"tam market adı\",\"reason\":\"gerekçe\"}],"
        "\"medium\":[...]}}."
    )
    raw = generate_match_analysis(
        context,
        api_key=api_key,
        model=model,
        instructions_override=instructions,
        json_mode=True,
    )
    try:
        package = json.loads(raw)
    except ValueError as exc:
        raise MatchAnalysisAIError("Yapay zekâ analiz paketini okuyamadı.") from exc
    analysis = str(package.get("analysis", "")).strip() if isinstance(package, dict) else ""
    if not analysis:
        raise MatchAnalysisAIError("Yapay zekâ analiz metni döndürmedi.")
    package["analysis"] = analysis[:12000]
    package["risk_selections"] = _validate_risk_selections(
        package.get("risk_selections", {}),
        context.get("model", {}).get("candidate_markets", {}),
    )
    if not any(package["risk_selections"].values()):
        raise MatchAnalysisAIError("Yapay zekâ geçerli risk seçimi döndürmedi.")
    return package


class _CommentaryContentError(MatchAnalysisAIError):
    """A content error for one match must not disable a healthy provider."""


class _CommentaryLanguageError(_CommentaryContentError):
    """A well-formed response contained non-Turkish commentary."""


_TURKISH_OUTPUT = (
    "Çıktı dili Türkçe (tr-TR). "
    "Takım ve lig adlarını, JSON anahtarlarını ve verilen pazar adlarını koru. "
    "analysis metnini ve her reason değerini yalnızca doğal Türkçe cümlelerle yaz. "
    "Veri alanlarının adlarını metne kopyalama. Beklenen gol, karşılıklı gol, "
    "ev sahibi, deplasman, alt ve üst terimlerini kullan. "
    "Maç sonucu 1 ev sahibi galibiyeti, 2 deplasman galibiyetidir. Kodlar gol farkı belirtmez. "
    "Yoruma '## Özet' başlığıyla başla. Gerekçede seçimi destekleyen veriyi Türkçe açıkla."
)


def generate_match_ai_packages(
    contexts: list[dict[str, Any]], *, api_key: str = "", model: str = "gemini-3.8-flash",
    fallback_providers: list[dict[str, Any]] | None = None,
    request_timeout_seconds: int = 90,
    fallback_delay_seconds: int = 20,
) -> dict[int, dict[str, Any]]:
    """Generate compact, match-specific packages in one quota-efficient request."""
    if not contexts:
        return {}
    instructions = (
        "Türkçe futbol analisti olarak her maçı ayrı değerlendir ve yalnızca verilen "
        "JSON'daki verilere dayan. Oyuncu, sakatlık, diziliş, oran veya haber uydurma. "
        "iddaa_odds doluysa yalnızca verilen IdDaa market/oranlarını kullan ve captured_at, "
        "quote_age_hours ile hours_before_kickoff değerlerini hesaba kat; eski fiyatı "
        "güncelmiş gibi anlatma. no_vig_market_probability marjdan "
        "arındırılmış piyasa olasılığıdır; raw_implied_probability marjı içerir. Uygun "
        "marketlerde yalnızca aynı seçim yönü ve aynı çizgi için bunu candidate_markets "
        "model olasılığıyla karşılaştırıp farkı "
        "model-piyasa ayrışması olarak yorumla; bunu kazanç fırsatı veya garanti sayma. "
        "Oran verisi yoksa oran yorumu yapma. "
        "confirmed_lineups mevcut maçın doğrulanmış kadrosudur. "
        "likely_lineups_from_previous_match her takımın kendi son maçındaki kadrodur; "
        "bugünkü kesin kadro diye anlatma, sakatlık/ceza/rotasyonla değişebileceğini söyle. "
        "Mevcut kadro eksikse önceki maç kadrosunu yalnız o takım için tahmini referans yap. "
        "previous_match_lineup_reference ile confirmed_lineups birlikte varsa ilk 11 "
        "değişikliklerini kadro farkı olarak özetle; değişikliklerin sebebini uydurma. "
        "commentary_quality_feedback varsa bu en az beş kullanıcının son 30 günlük toplu "
        "geri bildirimidir. Yalnızca anlatım biçimini iyileştir; maç verisini veya tahmini "
        "değiştiren bir girdi değildir. Tekil etiketleri genelleme. "
        "Geçmiş xG/xA/korner/şut/isabetli şut/topa sahip olma ve devre skorları gözlemdir; null veriyi uydurma, ilgili "
        "sample_size alanlarını dikkate al ve geçmiş xG'yi model beklenen golünden ayır. "
        "Her takımın formunu mümkün olduğunda son maç G/B/M toplamı ve maç başı puanıyla; "
        "hücum üretimini gol ve mevcut xG ortalamalarıyla açıkla. Bu istatistiklerin "
        "örnek sayısı azsa güven düzeyini düşür. Şutlar hücum hacmi, isabetli şutlar kaleyi "
        "bulan denemeler, possession ölçülen maçların topa sahip olma oranıdır; bunlardan "
        "diziliş veya pres çıkarma. Taktik senaryoları veriye bağlı koşullu "
        "çıkarım olarak yaz; veri yoksa varsayım olduğunu açıkça belirt. "
        "home_venue_summary ev sahibinin, away_venue_summary deplasmanın saha özelindeki "
        "formudur. Üçten az maç varsa örneklemin sınırlı olduğunu belirt. goals_minus_xg "
        "farkını yakın dönem gözlemi olarak yorumla; az örnekle kalıcı hücum becerisi çıkarma. "
        "score_distribution içindeki tam skor değerleri tekil skor olasılıklarıdır; "
        "en olası skoru kesin sonuç gibi anlatma. İlk üç skorun toplam payıyla 1X2 ve gol "
        "olasılıklarını birbirine karıştırma. period_forecasts varsa first_half ve "
        "second_half ayrı dönem tahminleridir; second_half yalnızca ikinci devre gollerini "
        "gösterir. history_matches ve takım örnek sayılarını dikkate al; null ise tahmin yoktur "
        "ve geçmiş devre skorlarıyla karıştırılmaz. Model zamanlama üretmediği için dakika/erken gol "
        "iddiasında bulunma. recent_form_comparisons ve venue_form_comparisons içindeki "
        "farklar ev sahibi eksi deplasmandır; null değerleri yorumlama. O maçta en belirgin "
        "iki sayısal farkı takım adları ve örnek sayılarıyla vurgula. Her maç için aynı genel "
        "girişleri tekrarlama ve istatistik desteklemediğinde baskın taraf iddiası kurma. "
        "home_recent_trend ve away_recent_trend son 3 maçı önceki 2 maçla karşılaştırır. "
        "Yalnızca available true ise trend kullan; sonucu küçük örneklemli kısa dönem "
        "sinyali olarak niteler, kesin eğilim diye sunma. "
        "historical_model_evaluation bu maça ait değildir, ayrılmış geçmiş değerlendirme "
        "örneklemidir. En az 30 maç yoksa model güvenilirliği hakkında hüküm verme. Yeterli "
        "örnek varsa sonucu ön değerlendirme olarak tanımla, sayıyı belirt ve kalite metriğini "
        "maç olasılığından ayrı tut. "
        "analysis alanında Türkçe, sade, net ve tekrarsız Markdown yorum yaz; giriş veya "
        "kapanış cümlesi ekleme. Tam olarak şu dört başlığı ve sırayı kullan: "
        "**Özet:** (maçın ana senaryosu, en belirgin model olasılıkları ve yalnızca "
        "eşleşen pazar/çizgi varsa model-oran kıyası; 1-2 cümle); "
        "**Form ve Oyun Profili:** (iki takımın son 5 maç G/B/M toplamı, maç başı puanı, "
        "attığı/yediği gol; mevcut ve anlamlıysa xG, xA, şut/isabetli şut, korner, "
        "topa sahip olma, devre ve saha ayrımı verileri; örnek sayılarını gözet); "
        "**Öne Çıkan Senaryolar ve Pazarlar:** (model skor dağılımı, 1X2, gol ve KG "
        "olasılıkları; varsa devre/korner tahminleri ve aynı çizgi-yön için oran kıyası); "
        "**Varyans ve Risk Notu:** (tekil skor olasılıklarının belirsizliğini, yeterli "
        "veri varsa geçmiş doğrulama örneklemini ve veri sınırlamalarını kısaca belirt). "
        "Her başlığın farklı işlevi olsun; aynı sayıyı farklı bölümlerde tekrarlama. "
        "Eksik, null veya boş alanları bağlamdan çıkar; verisi bulunmayan xG, kadro, oran, "
        "devre ya da korner için 'veri yok' diye ayrı cümle kurma. Ek metrikleri yalnızca "
        "senaryoya katkı sağlıyorsa kullan. Bir istatistikten desteklenmeyen oyun planı, "
        "baskı veya kırılma noktası uydurma. Modelin hesapladığı skor ve olasılıkları "
        "değiştirme. En yüksek olasılıklı skoru kesin sonuç gibi sunma. Oran kıyasını "
        "yalnızca aynı market ve aynı çizgi için yap; oran zamanı eskiyse bunu belirt. "
        "Kadro verisi önceki maça aitse bugünkü kesin ilk 11 gibi sunma. 'Kesin', 'banko', "
        "'garanti' veya kazanç vaadi kullanma. Pazar seçimlerini analysis içinde "
        "tekrarlama; bunları ayrıca risk_selections alanına yaz. Her risk grubuna farklı "
        "market türlerinden iki geçerli seçim koy: low temkinli, medium dengeli; yüksek "
        "riskli seçim üretme ve market olasılıklarını değiştirme. Her girişteki match_id "
        "değerini aynen koru. JSON nesnesinde önce risk_selections, sonra analysis "
        "alanını üret. Yalnızca bu JSON şemasını döndür: "
        "{\"matches\":[{\"match_id\":123,"
        "\"risk_selections\":{\"low\":[{\"market\":\"...\",\"reason\":\"...\"}],"
        "\"medium\":[...]},\"analysis\":\"...\"}]}"
    )
    selection_schema = {
        "type": "ARRAY",
        "items": {
            "type": "OBJECT",
            "properties": {
                "market": {"type": "STRING"},
                "reason": {"type": "STRING"},
            },
            "required": ["market", "reason"],
        },
    }
    response_schema = {
        "type": "OBJECT",
        "properties": {
            "matches": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "match_id": {"type": "INTEGER"},
                        "risk_selections": {
                            "type": "OBJECT",
                            "properties": {
                                "low": selection_schema,
                                "medium": selection_schema,
                            },
                            "required": ["low", "medium"],
                        },
                        "analysis": {"type": "STRING"},
                    },
                    "required": ["match_id", "risk_selections", "analysis"],
                },
            },
        },
        "required": ["matches"],
    }
    providers = [
        {"provider": "google", "name": "Google Gemini", "api_key": api_key, "model": model},
        *(fallback_providers or []),
    ]
    provider_errors: list[str] = []
    for provider_config in providers:
        provider_key = provider_config.get("api_key", "")
        if not provider_key:
            continue
        provider_name = provider_config.get("name", provider_config.get("provider", "AI"))
        if provider_config.get("_disabled"):
            provider_errors.append(
                f"{provider_name}: {provider_config.get('_last_error', 'önceki istekte kullanılamadı')}"
            )
            continue
        provider_type = provider_config.get("provider", "google")
        if provider_type != "google" and len(contexts) > 1:
            # Free provider tiers often have much tighter per-minute token
            # limits. Send compact, single-match requests so fallback does not
            # fail on the same oversized batch that exhausted Gemini.
            compact_contexts = [
                _compact_fallback_match_context(context) for context in contexts
            ]
            packages: dict[int, dict[str, Any]] = {}
            other_fallbacks = [
                item
                for item in fallback_providers or []
                if item is not provider_config
            ]
            for index, compact_context in enumerate(compact_contexts):
                active_fallbacks = [provider_config, *other_fallbacks]
                active_provider = next(
                    (
                        item
                        for item in active_fallbacks
                        if item.get("api_key") and not item.get("_disabled")
                    ),
                    None,
                )
                if index and active_provider:
                    delay = int(
                        active_provider.get(
                            "request_delay_seconds", fallback_delay_seconds
                        )
                    )
                    if delay > 0:
                        time.sleep(delay)
                try:
                    packages.update(
                        generate_match_ai_packages(
                            [compact_context],
                            fallback_providers=[provider_config, *other_fallbacks],
                            request_timeout_seconds=request_timeout_seconds,
                            fallback_delay_seconds=fallback_delay_seconds,
                        )
                    )
                except MatchAnalysisAIError as exc:
                    provider_errors.append(f"{provider_name}: {exc}")
            if packages:
                return packages
            continue
        provider_instructions = instructions
        provider_output_tokens = 16384
        if provider_type != "google":
            provider_instructions = (
                "Yalnızca sade ve doğal Türkçe yaz. 'match', 'goal', 'score', 'points/match' "
                "gibi İngilizce futbol terimleri kullanma. xG kısaltmasını kullanman gerekirse "
                "ilk geçtiği yerde 'beklenen gol (xG)' diye açıkla. Her maçı yalnızca verilen JSON verisiyle yorumla; "
                "eksik kadro, sakatlık, oran, istatistik veya haber uydurma. Geçmiş sonuçları "
                "model tahminlerinden açıkça ayır. Sayıları yalnızca aynı adlı JSON alanından "
                "al; ev sahibi ile deplasmanın verilerini karıştırma. Son 5 maçın gol ve puan "
                "ortalamalarını ve örnek sayısını veride bulunuyorsa anlaşılır biçimde açıkla. "
                "Bir takımın galibiyet olasılığı en yüksek olsa bile 'kazanacak' deme; 'modelin "
                "en yüksek sonucu ... olasılığı' diye yaz ve yüzdeyi belirt. Kesin skor yazarsan "
                "bunun yalnızca tekil skorlar içindeki en yüksek olasılık olduğunu, garanti "
                "olmadığını açıkla. Beklenen golün kesin skor olmadığını belirt. Veriler "
                "birbiriyle çelişiyorsa çelişkiyi ve veri sınırını açıkça söyle. Analizi "
                "sade, ayrıntılı ama tekrarsız tut ve tam olarak şu dört Markdown başlığını "
                "bu sırayla kullan: Özet, Form ve Oyun Profili, Öne Çıkan Senaryolar ve "
                "Pazarlar, Varyans ve Risk Notu. Boş verilerden söz etme. Ana modelin skor "
                "ve olasılık tahminlerini koru. Yalnızca mevcut ve senaryoya katkı sağlayan "
                "istatistikleri kullan; oranı yalnızca aynı market ve aynı çizgiyle kıyasla. "
                "Devre/korner tahminlerini varsa bağlamıyla açıkla; önceki maç kadrosunu "
                "bugünün kesin ilk 11'i gibi sunma. Örneklem ve doğrulama sınırlarını risk "
                "bölümünde belirt. Giriş/kapanış cümlesi ve tekrar ekleme. AI seçimlerini "
                "analiz metnine tekrar yazma; bunlar risk_selections alanında ayrı gösterilir. "
                "Sadece candidate_markets içindeki tam adları seç; low ve medium gruplarına "
                "farklı market türlerinden birer kısa gerekçeli seçim yaz. Kesinlik veya kazanç "
                "garantisi verme. Girdi match_id değerlerini koru. "
                "Her maçta risk_selections ve analysis alanları zorunludur. JSON nesnesinde "
                "risk_selections alanını analysis alanından önce yaz; low ve medium "
                "dizilerinin ikisi de bulunmalıdır. "
                'JSON biçimi: {"matches":[{"match_id":123,'
                '"risk_selections":{"low":[{"market":"...","reason":"..."}],'
                '"medium":[{"market":"...","reason":"..."}]},"analysis":"..."}]}. '
                "Yalnızca bu JSON nesnesini döndür."
            )
            provider_output_tokens = 1200
        nvidia = (
            str(provider_config.get("base_url") or "").rstrip("/") == NVIDIA_API_URL
            or provider_name == "NVIDIA NIM"
        )
        request_context: dict[str, Any] = {"matches": contexts}
        if nvidia:
            # Single-match runs used to send the full English model description,
            # unlike the already compacted per-match calls in a fallback batch.
            request_context["matches"] = [
                turkish_input_labels(_compact_fallback_match_context(c)) for c in contexts
            ]
            request_context["yazım_kuralı"] = _TURKISH_OUTPUT
            provider_instructions = _TURKISH_OUTPUT + (
                " Yalnızca verilen maçı ve sayısal verileri kullan. Oyuncu, sakatlık, kadro "
                "ve haber uydurma. Dört Markdown başlığı kullan, her biri altında en fazla "
                "iki kısa cümle yaz. 'Özet' bölümünde en olası maç sonucunu ve yüzdesini belirt. "
                "'Form ve Oyun Profili' bölümünde son maçların sayı ve ortalamalarını karşılaştır. "
                "İç saha, dış saha ve genel formu ayır. 'Öne Çıkan Senaryolar ve Pazarlar' "
                "bölümünde modelin beklenen gollerini ve varsa aynı pazardaki İddaa olasılığını "
                "karşılaştır. 'Varyans ve Risk Notu' bölümünde belirsizliği açıkla. "
                "Eksik verileri atla. Skoru veya kazancı kesin gibi sunma. "
                "Yalnızca candidate_markets içindeki adları aynen kullan. Düşük risk için "
                "en az %60, orta risk için %30 ile %72 arasında olasılıklı farklı birer seçim "
                "ve her biri için Türkçe bir cümle yaz. Uygun seçim yoksa diziyi boş bırak. "
                "Girdideki match_id sayısını koru. Yalnızca şu biçimde JSON döndür. "
                '{"matches":[{"match_id":123,"risk_selections":{"low":[{"market":"...",'
                '"reason":"Türkçe gerekçe"}],"medium":[{"market":"...",'
                '"reason":"Türkçe gerekçe"}]},"analysis":"## Özet\\n..."}]}'
            )

        def request_commentary() -> str:
            return generate_match_analysis(
                request_context,
                api_key=provider_key,
                model=provider_config.get("model", model),
                instructions_override=provider_instructions,
                json_mode=True,
                max_output_tokens=int(
                    provider_config.get("max_output_tokens", provider_output_tokens)
                ),
                response_schema=response_schema,
                provider=provider_type,
                base_url=provider_config.get("base_url"),
                strict_json_schema=bool(provider_config.get("strict_json_schema")),
                reasoning_effort=provider_config.get("reasoning_effort"),
                extra_body=provider_config.get("extra_body"),
                request_timeout_seconds=int(
                    provider_config.get(
                        "request_timeout_seconds", request_timeout_seconds
                    )
                ),
            )

        try:
            raw = request_commentary()
            try:
                packages = _parse_match_packages(raw, contexts)
            except _CommentaryLanguageError:
                if not nvidia:
                    raise
                print("NVIDIA NIM: Türkçe dil kontrolü başarısız, yorum bir kez yenileniyor.")
                # Translate the actual response without asking for a new prediction.
                provider_instructions = _TURKISH_OUTPUT + (
                    " Verilen JSON içindeki analysis ve reason metinlerini Türkçeye çevir. "
                    "Maç sonucu kodunu gol farkıyla karıştıran ifadeleri düzelt. "
                    "Sayıları, maç kimliğini, seçimleri ve JSON yapısını değiştirme. "
                    "Yalnızca düzeltilmiş JSON nesnesini döndür."
                )
                request_context = {"yeniden_yaz": json.loads(raw)}
                packages = _parse_match_packages(request_commentary(), contexts)
            if provider_name != "Google Gemini":
                print(f"AI commentary generated using fallback provider: {provider_name}")
            return packages
        except _CommentaryContentError as exc:
            provider_errors.append(f"{provider_name}: {exc}")
        except MatchAnalysisAIError as exc:
            provider_errors.append(f"{provider_name}: {exc}")
            provider_config["_last_error"] = str(exc)
            provider_config["_disabled"] = True
    if not provider_errors:
        raise MatchAnalysisAIError("Hiçbir yapay zekâ sağlayıcısı için API anahtarı yapılandırılmamış.")
    raise MatchAnalysisAIError(
        "Tüm yapılandırılmış yapay zekâ sağlayıcıları başarısız oldu. "
        + " | ".join(provider_errors)
    )


def _parse_match_packages(
    raw: str, contexts: list[dict[str, Any]]
) -> dict[int, dict[str, Any]]:
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise _CommentaryContentError("Yapay zekâ maç paketlerini JSON olarak döndürmedi.") from exc
    context_by_id = {
        int(item["match_id"]): item
        for item in contexts
        if item.get("match_id") is not None
    }
    packages: dict[int, dict[str, Any]] = {}
    language_failures = []
    matches = payload.get("matches", []) if isinstance(payload, dict) else []
    if (
        not matches
        and len(contexts) == 1
        and isinstance(payload, dict)
        and payload.get("analysis")
    ):
        matches = [{**payload, "match_id": contexts[0].get("match_id")}]
    for item in matches if isinstance(matches, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            match_id = int(item["match_id"])
        except (KeyError, TypeError, ValueError):
            continue
        context = context_by_id.get(match_id)
        analysis = item.get("analysis")
        analysis = analysis.strip() if isinstance(analysis, str) else ""
        if context is None or not analysis:
            continue
        selections = _validate_risk_selections(
            item.get("risk_selections", {}),
            context.get("model", {}).get("candidate_markets", {}),
        )
        if not turkish_commentary(analysis[:12000], selections):
            language_failures.append(match_id)
            continue
        packages[match_id] = {
            "analysis": analysis[:12000],
            "risk_selections": selections,
        }
    if not packages and language_failures:
        raise _CommentaryLanguageError(
            f"Türkçe yorum veya seçim gerekçesi doğrulanamadı. Maçlar {language_failures}"
        )
    if not packages:
        raise _CommentaryContentError("Yapay zekâ geçerli maç paketi döndürmedi.")
    return packages


def _compact_fallback_match_context(context: dict[str, Any]) -> dict[str, Any]:
    """Keep fallback-provider inputs small while retaining forecast evidence."""
    compact = {
        key: context.get(key)
        for key in (
            "match",
            "model",
            "match_id",
            "iddaa_odds",
            "confirmed_lineups",
            "likely_lineups_from_previous_match",
            "previous_match_lineup_reference",
            "available_lineup_or_injury_information",
        )
        if key in context
    }
    source_model = context.get("model") or {}
    model_keys = (
        "most_likely_score",
        "expected_goals",
        "probabilities",
        "candidate_markets",
        "score_distribution",
        "period_forecasts",
        "league_history_matches",
        "home_recent_summary",
        "away_recent_summary",
        "home_venue_summary",
        "away_venue_summary",
        "recent_form_comparisons",
        "venue_form_comparisons",
        "expected_goals_comparison",
        "historical_model_evaluation",
        "recent_data_recency_days",
    )
    compact["model"] = {
        key: source_model[key] for key in model_keys if key in source_model
    }
    for summary_key in ("home_recent_summary", "away_recent_summary"):
        summary = source_model.get(summary_key)
        if isinstance(summary, dict):
            compact["model"][summary_key] = summary
    return _without_empty_context(compact) or {}


def _validate_risk_selections(
    result: Any, allowed: Any
) -> dict[str, list[dict[str, Any]]]:
    validated: dict[str, list[dict[str, Any]]] = {"low": [], "medium": []}
    used: set[str] = set()
    if not isinstance(result, dict) or not isinstance(allowed, dict):
        return validated
    for profile in validated:
        items = result.get(profile, [])
        if not isinstance(items, list):
            continue
        used_families: set[str] = set()
        for item in items[:2]:
            if not isinstance(item, dict):
                continue
            market = str(item.get("market", "")).strip()
            reason = str(item.get("reason", "")).strip()
            try:
                probability = float(allowed.get(market, -1)) if market in allowed else -1
            except (TypeError, ValueError):
                continue
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                continue
            family = _market_family(market)
            in_band = (
                probability >= 0.60
                if profile == "low"
                else 0.30 <= probability <= 0.72
            )
            if (
                market in allowed
                and market not in used
                and family not in used_families
                and reason
                and in_band
            ):
                validated[profile].append(
                    {
                        "market": market,
                        "reason": reason[:300],
                        "model_probability": probability,
                    }
                )
                used.add(market)
                used_families.add(family)
    return validated


def coupon_market_key(match_id: int, market: str) -> tuple[int, str]:
    """Return a stable key for a market on one fixture."""
    return int(match_id), " ".join(str(market).casefold().split())


def coupon_price_eligible(price: Any, minimum: float | None) -> bool:
    """Never relax an explicit per-selection price floor, including for fallback picks."""
    if minimum is None:
        return True
    try:
        value = float(price)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value > 1 and value >= minimum


NVIDIA_MIN_PROBABILITY = 0.60


def coupon_variants_for_market(candidate: dict[str, Any]) -> list[str]:
    probability = float(candidate["probability"])
    profiles = candidate.get("profiles", [])
    variants = []
    # The medium risk band's upper bound belongs to match analysis, not coupons.
    if ("medium" in profiles and probability >= 0.55) or ("low" in profiles and probability >= 0.60):
        variants.append("balanced")
    if ("medium" in profiles or "low" in profiles) and probability >= 0.50:
        variants.append("mixed")
    return variants


def coupon_capacity(candidates: Iterable[dict[str, Any]]) -> tuple[int, int, int]:
    """Count eligible fixtures and distinct slots across the two coupons."""
    mixed: dict[int, set[str]] = {}
    balanced: set[int] = set()
    for candidate in candidates:
        variants = coupon_variants_for_market(candidate)
        mid, market = coupon_market_key(candidate["match_id"], candidate["market"])
        if "mixed" in variants:
            mixed.setdefault(mid, set()).add(market)
        if "balanced" in variants:
            balanced.add(mid)
    # Every balanced option is also mixed. Sharing a fixture requires two markets.
    capacity = len(mixed) + sum(len(mixed[mid]) > 1 for mid in balanced)
    return len(balanced), len(mixed), capacity


def coupon_reason(reason: str, probability: float) -> str:
    """Use the stored probability for explicit model claims, including older cards."""
    percent = f"%{probability * 100:.1f}"
    number = r"(?:%\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*%)"
    model = r"model\s+olasılı[ğk]\w*"
    reason = re.sub(rf"{number}(?=\s+{model})", percent, reason, flags=re.I)
    return re.sub(rf"({model}\s*[:=]?\s*){number}", rf"\g<1>{percent}", reason, flags=re.I)


AUTO_COMPLETION_REASON = "Kayıtlı model tahminiyle otomatik tamamlandı."


def _coupon_order_error(balanced: dict[str, Any], mixed: dict[str, Any]) -> str:
    """Check both products independently before display rounding or persistence."""
    def joint(coupon: dict[str, Any]) -> float:
        return math.prod(pick["probability"] for pick in coupon["picks"])

    errors = []
    if joint(balanced) < joint(mixed):
        errors.append("balanced kuponunun birleşik olasılığı mixed kuponundan düşük.")
    b_price = coupon_total_odds(pick.get("iddaa_odds") for pick in balanced["picks"])
    m_price = coupon_total_odds(pick.get("iddaa_odds") for pick in mixed["picks"])
    if b_price is not None and m_price is not None and b_price > m_price:
        errors.append(f"balanced toplam oranı ({b_price}) mixed toplam oranından ({m_price}) yüksek.")
    return " ".join(errors)


def _nvidia_groups(allowed: dict[str, dict[str, Any]], legs: int) -> Iterable[tuple[str, ...]]:
    """Enumerate small pools. Sample complementary groups for large match days."""
    if math.comb(len(allowed), legs) <= 400:
        yield from combinations(allowed, legs)
        return
    by_match: dict[int, dict[str, str]] = {}
    for ref in sorted(allowed, key=lambda key: allowed[key]["probability"], reverse=True):
        pick = allowed[ref]
        mid, market = coupon_market_key(pick["match_id"], pick["market"])
        by_match.setdefault(mid, {}).setdefault(market, ref)
    fixtures = list(by_match)
    shared = [mid for mid in fixtures if len(by_match[mid]) >= 2]
    overlap = max(0, 2 * legs - len(fixtures))
    if overlap > len(shared):
        return
    # Local, reproducible sampling. Each draw supplies both sides, even when
    # the only way to form a pair is to share fixtures with different markets.
    rng = random.Random(0)
    for attempt in range(160):
        common = shared[:overlap]
        separate = [mid for mid in fixtures if mid not in common][:2 * (legs - overlap)]
        options = {mid: list(by_match[mid].values()) for mid in common + separate}
        if attempt >= 40:
            for refs in options.values():
                rng.shuffle(refs)
        for side in (0, 1):
            refs = [options[mid][side] for mid in common]
            refs.extend(options[mid][0] for mid in separate[side::2])
            yield tuple(sorted(refs))
        rng.shuffle(shared)
        rng.shuffle(fixtures)


def _nvidia_pairs(allowed: dict[str, dict[str, Any]], legs: int) -> list[dict[str, Any]]:
    """Prevalidate the first prompt. Never use these groups to fill a reply."""
    groups = []
    for refs in dict.fromkeys(_nvidia_groups(allowed, legs)):
        picks = [allowed[ref] for ref in refs]
        fixtures = {p["match_id"] for p in picks}
        if len(fixtures) != legs:
            continue
        total = coupon_total_odds(p.get("iddaa_odds") for p in picks)
        probability = math.prod(p["probability"] for p in picks)
        markets = {coupon_market_key(p["match_id"], p["market"]) for p in picks}
        groups.append((refs, fixtures, markets, probability, total))
    # At the NVIDIA floor each candidate qualifies for either variant.
    pairs = (
        (len(b_games | m_games), bp * mp, b, m)
        for b, b_games, b_keys, bp, bo in groups
        for m, m_games, m_keys, mp, mo in groups
        if bp >= mp and (bo is None or mo is None or bo <= mo) and b_keys.isdisjoint(m_keys)
    )
    return [
        {"balanced": list(b), "mixed": list(m)}
        for _, _, b, m in nlargest(8, pairs)
    ]


def _first_reason_schema(context: dict, sentence: dict[str, str]) -> dict[str, str]:
    """Constrain the first draft's figures without supplying the prose."""
    facts = context.get("gerekce_1", context).get("İstatistik", {})
    if "pattern" not in sentence:
        return sentence
    size = facts.get("İncelenen son maç sayısı")
    hits = facts.get("Olayın görüldüğü maç sayısı")
    if (hits, size) == ("4", "5") and facts.get("Olay", "").endswith(" yenilmedi"):
        return {"type": "string", "pattern": (
            r"^[^.!?\r\n]{1,60} son 5 karşılaşma(nın|sının) 4['’]ünden (yenilgisiz|mağlup olmadan) ayrıldı\.$"
        )}
    if ((hits, size) in (("3", "4"), ("4", "5"))
            and facts.get("Olay", "").endswith(" berabere kalmadı")):
        return {"type": "string", "pattern": (
            r"^[^.!?\r\n]{1,50}( takımının|['’]n?[ıiuü]n) (oynadığı son " + size
            + r" maçın|son " + size + r" maçının) " + hits + r"['’]ünde bir kazanan çıktı\.$"
        )}
    if (size in ("3", "4", "5") and size == facts.get("Olayın görüldüğü maç sayısı")
            and (" maçlarında toplam " in facts.get("Olay", "") or facts.get("Olay", "").endswith(" berabere kalmadı"))):
        # Require the genitive case for a complete series. The club, event
        # and sentence itself still come from the writer.
        ending = r"[^.!?\r\n]+"
        if facts["Olay"].endswith(" berabere kalmadı"):
            # End with the outcome instead of restating it as a negative.
            ending = r"(bir kazanan çıktı|bir taraf kazandı|kazanan belli oldu)"
        return {"type": "string", "pattern": (
            r"^[^.!?\r\n]+ " + size + " maçının tamamında " + ending + r"\.$"
        )}
    percentages = [p for p in facts.values() if re.fullmatch(r"%\d{1,3},\d", str(p))]
    # Bind the subject without guessing a foreign name's Turkish suffix.
    club = next((k.removesuffix(" galibiyeti").removesuffix(" yenilmeme olasılığı")
                 for k in facts if k.endswith((" galibiyeti", " yenilmeme olasılığı"))), "")
    home, sep, away = context.get("Maç", "").partition(" – ")
    safe_fixture = sep and all(re.fullmatch(r"[\w -]+", team) for team in (home, away))
    comparison = facts.get("gol beklentisi ve pazar sınırı", "").split()
    if safe_fixture and len(comparison) == 3 and context.get("gerekce_1", context).get("Odak") == "eşik":
        value, sign, limit = comparison
        label = next(k for k in facts if k.endswith(" beklenen gol"))
        subject = label.removesuffix(" beklenen gol")
        if subject == "Maç toplamı":
            prefix = home + " (ile|ve) " + away + " (maçında|karşılaşmasında) iki takım için"
        elif subject in (home, away):
            prefix = subject + " için"
        else:
            return sentence
        return {"type": "string", "pattern": (
            "^" + prefix + " (hesaplanan |tahmini )?gol beklentisi " + value + " ile "
            + limit + " gol (eşiğinin|sınırının) " + ("altında" if sign == "<" else "üzerinde")
            + r"( kalıyor)?\.$"
        )}
    if safe_fixture and context.get("gerekce_1", context).get("Odak") == "kazanan" and len(percentages) == 2:
        return {"type": "string", "pattern": (
            "^Model,? " + home + " galibiyetine " + percentages[0] + ", " + away
            + " galibiyetine (ise )?" + percentages[1] + r" (şans|ihtimal) veriyor\.$"
        )}
    if safe_fixture and len(percentages) == 2 and list(facts) == [home + " galibiyeti", away + " galibiyeti"]:
        return {"type": "string", "pattern": (
            "^(Galibiyet|Kazanma) (olasılığı|şansı|ihtimali) " + home + " için " + percentages[0]
            + ", " + away + " için (ise )?" + percentages[1] + r"\.$"
        )}
    if club and re.fullmatch(r"[\w -]+", club):
        if len(percentages) == 2 and "beraberlik" in facts:
            # Keep percentages adjacent to the right event in either input order.
            win_first = next(iter(facts)) != "beraberlik"
            if context.get("gerekce_1", context).get("Odak") == "dağılım":
                win, draw = "(galibiyete|kazanma ihtimaline)", "(beraberliğe|maçın berabere bitmesine)"
                left, right = (win, draw) if win_first else (draw, win)
                return {"type": "string", "pattern": (
                    "^Model " + club + " için " + left + " " + percentages[0]
                    + ", " + right + " " + percentages[1] + r" (ihtimal|şans) veriyor\.$"
                )}
            win = "(galibiyet|kazanma|maçı kazanma) (şansı|ihtimali|olasılığı)"
            draw = "(beraberlik|maçın berabere bitme) (ihtimali|olasılığı)"
            left, right = (win, draw) if win_first else (draw, win)
            return {"type": "string", "pattern": (
                "^" + club + " için " + left + " " + percentages[0]
                + ", " + right + " ise " + percentages[1] + r"\.$"
            )}
        if len(percentages) == 1 and evidence_angle(facts) == "unbeaten":
            return {"type": "string", "pattern": (
                "^" + club + r" için [^.!?%\r\n]{0,50}(yenilme|kaybetme)[^.!?%\r\n]+ "
                + percentages[0] + r"\.$"
            )}
    if len(percentages) == 1 and evidence_angle(facts) == "unbeaten":
        return {"type": "string", "pattern": r"^[^.!?%\r\n]+(yenilme|kaybetme)[^.!?%\r\n]+ " + percentages[0] + r"\.$"}
    if len(facts) == len(percentages) == 1 and evidence_angle(facts) == "team_range":
        event = next(iter(facts)).removesuffix(" olasılığı")
        if re.fullmatch(r"[\w -]+", event) and context.get("gerekce_1", context).get("Odak") == "takım":
            return {"type": "string", "pattern": (
                "^Model,? " + event + " (olasılığını|ihtimalini) "
                + percentages[0] + r" olarak (hesaplıyor|öngörüyor)\.$"
            )}
        if re.fullmatch(r"[\w -]+", event):
            return {"type": "string", "pattern": (
                "^" + event + " (olasılığı|ihtimali|şansı) " + percentages[0] + r"\.$"
            )}
    if len(facts) == len(percentages) == 1 and evidence_angle(facts) == "goal_range":
        if context.get("gerekce_1", context).get("Odak") == "sınır" and safe_fixture:
            return {"type": "string", "pattern": (
                "^" + home + " (ile|ve) " + away + " (maçının|karşılaşmasının) "
                + next(iter(facts)) + " ile (bitme|tamamlanma) (ihtimali|olasılığı) "
                + percentages[0] + r"\.$"
            )}
        if context.get("gerekce_1", context).get("Yüzde konumu") == "aralık" and safe_fixture:
            return {"type": "string", "pattern": (
                "^" + home + " (ile|ve) " + away + " (maçında|karşılaşmasında) model "
                + percentages[0] + " (olasılıkla|ihtimalle) " + next(iter(facts))
                + r" (öngörüyor|bekliyor)\.$"
            )}
        if context.get("gerekce_1", context).get("Yüzde konumu") == "model":
            if not safe_fixture:
                return sentence
            return {"type": "string", "pattern": (
                "^Model,? " + home + " (ile|ve) " + away + " (maçında|karşılaşmasında) "
                + "toplam gol sayısının " + next(iter(facts))[7:-4] + " olmasına "
                + percentages[0] + r" (ihtimal|şans) veriyor\.$"
            )}
        if context.get("gerekce_1", context).get("Yüzde konumu") == "son":
            return {"type": "string", "pattern": r"^[^.!?%\r\n]{1,160} " + percentages[0] + r"\.$"}
        # Lead with the measured probability, leaving the phrasing to NIM.
        return {"type": "string", "pattern": "^" + percentages[0] + r"[^.!?%\r\n]+\.$"}
    if len(facts) == len(percentages) == 2:
        # The prompt specifies this same ordering. A third (computed)
        # percentage used to invalidate otherwise sound paired comparisons.
        # Bound the text between figures so decoding cannot consume the
        # entire response budget while waiting for the next percentage.
        gap = r"[^.!?%\r\n]{0,96}"
        # For nominal comparisons the last percentage completes the
        # sentence. Do not append a spurious passive verb.
        angle = evidence_angle(facts)
        nominal = angle in {"draw_risk", "scoring"} or "beraberlik" in facts
        # A short nominal comparison can otherwise omit the subject entirely.
        # Only insert literal team names safe in the provider's regex dialect.
        lead = ""
        home, sep, away = context.get("Maç", "").partition(" – ")
        between = gap
        if angle == "draw_risk" and sep and re.fullmatch(r"[\w -]+", home):
            lead = home + " "
            between = r", bir [^.!?%,\r\n]{1,55} "
        elif angle == "scoring":
            lead = "Karşılıklı gol "
            if sep and re.fullmatch(r"[\w -]+", away):
                between = ", " + away + " " + gap
        tail = "" if nominal else gap
        return {"type": "string", "pattern": "^" + lead + gap + between.join(percentages) + tail + r"\.$"}
    return sentence


def _write_nvidia_reason(
    context: dict[str, Any], provider: dict[str, Any],
) -> list[str]:
    """One isolated writing request. Neither other fixtures nor odds enter it."""
    fields = ["gerekce_1", "gerekce_2", "gerekce_3"]
    sentence = {"type": "string"}
    # Keep punctuation in official names possible. Otherwise constrain the
    # writer at decoding time too, before the independent prose checks.
    if not re.search(r"[.!?]", context.get("Maç", "")):
        sentence["pattern"] = r"^[^.!?\r\n]{1,200}\.$"
    properties = dict.fromkeys(fields, sentence)
    properties["gerekce_1"] = _first_reason_schema(context, sentence)
    raw = generate_match_analysis(
        context, api_key=provider["api_key"], model=NVIDIA_REASON_MODEL,
        provider=provider["provider"], base_url=provider["base_url"],
        extra_body=provider.get("extra_body"), max_output_tokens=1024,
        json_mode=True, strict_json_schema=True,
        response_schema={"type": "object", "required": fields,
                         "properties": properties},
        request_timeout_seconds=int(provider.get("reason_timeout_seconds", provider.get("request_timeout_seconds", 90))),
        instructions_override=(
            "Türkçe spor editörüsün. Her JSON alanı en az 35 karakter, 10–24 kelimelik "
            "tek bir bağımsız cümle olsun. Her cümlede en az bir takımın tam adını yaz. "
            "gerekce_1 yayımlanacak ana cümledir. Önce o maçın belirleyici verisini seçimin "
            "yönüyle ilişkilendir. İlk cümleyi yazmadan önce takım adını, veri sahibini, "
            "sayıları ve Türkçe ekleri kontrol et. Diğer iki alan bağımsız alternatiflerdir. "
            "Yalnızca verilen istatistiği açıkla, sayıları rakamla ve eksiksiz aktar. "
            "Girdide gerekce_1, gerekce_2 ve gerekce_3 varsa her alan için yalnız o alanın sorusunu "
            "kendi istatistiğiyle yanıtla. Tek soru varsa üç ayrı anlatım kullan. "
            "Her alan tek başına okunacak. Sayıları alanlar arasında paylaştırma. "
            "Her cümlede o maçı ayırt eden bulguyu öne çıkar. Veri etiketlerini cümleye yapıştırma. "
            "Doğal, yalın Türkçe kullan. Takım adlarına gereken ekleri getir, yüklemleri değiştir. "
            "Olasılık bildirirken modelin neye hangi ihtimali verdiğini doğrudan anlat. "
            "Yüzdeleri isim cümlesiyle aktar. Gereksiz edilgen fiil ekleme. "
            "Gereksiz 'olarak değerlendirilebilir' ve 'olarak tahmin edilir' kalıplarından kaçın. "
            "Seçimin desteklendiğini söylemek yerine nedenini açıkla. Kesinlik iddia etme. "
            "Ondalık sayılarda virgül kullan. Yalnız cümlenin sonunda tek nokta kullan. "
            "Başlık, madde işareti ve sıra numarası kullanma."
        ),
    )
    payload = _parse_coupon_response(raw)
    if not isinstance(payload, dict) or set(payload) != set(fields) or not all(
        isinstance(payload[field], str) for field in fields
    ):
        raise ValueError("NVIDIA üç ayrı gerekçe alanı döndürmedi.")
    return [payload[field] for field in fields]


def _distinct_reasons(
    options: list[list[tuple[int, str, tuple[str, ...]]]],
    angles: dict[tuple[int, int], str] | None = None,
) -> dict[int, tuple[int, str]]:
    """Find a compatible set within the first replies, never rerolling a pick."""
    angles = angles or {}
    # Options are ordered balanced then mixed, with equal numbers of picks.
    legs = len(options) // 2

    def conflict(index, rank, other, other_rank, scope):
        angle = angles.get((index, rank))
        if not angle or angle != angles.get((other, other_rank)):
            return False
        same_coupon = (index < legs) == (other < legs)
        # A team mean and a match mean still make the same comparison.
        return scope == "pair" or (same_coupon and (scope == "coupon" or angle in {"goal_mean", "goal_range"}))

    # There are at most three alternatives per pick. Resolve the most
    # constrained pick first, then prune conflicts before exploring a branch.
    def assign(remaining, scope):
        if not remaining:
            return {}
        index = min(remaining, key=lambda i: len(remaining[i]))
        tried = set()
        best = None
        best_count = -1
        upper = sum(any(item[0] == 1 for item in group) for group in remaining.values())
        for rank, reason, pattern in remaining[index]:
            rest = {
                i: [option for option in choices if not conflict(index, rank, i, option[0], scope)
                    and not repeated_pattern(option[2], [pattern])]
                for i, choices in remaining.items() if i != index
            }
            state = tuple(tuple(item[0] for item in choices) for choices in rest.values())
            if not all(rest.values()) or state in tried:
                continue
            tried.add(state)
            possible = int(rank == 1) + sum(1 in ranks for ranks in state)
            if possible <= best_count:
                continue
            if (solution := assign(rest, scope)) is not None:
                solution[index] = rank, reason
                count = sum(r == 1 for r, _ in solution.values())
                if count == upper:
                    return solution
                if count > best_count:
                    best, best_count = solution, count
        return best

    # Longer coupons can have more picks than distinct sources. Keep the
    # wording checks and the match-mean exclusion in every search.
    for scope in (("pair", "coupon", "wording") if angles else ("wording",)):
        selected = assign(dict(enumerate(options)), scope)
        if selected is not None:
            return selected
    raise ValueError("Gerekçeler aynı kalıpla tekrarlanıyor. Benzersiz bir grup bulunamadı.")


def _fresh_evidence(candidate, facts, previous_patterns):
    """Skip a saturated streak prompt when the matrix provides independent support."""
    if not any("son" in p and "sayı" in p and any(w.startswith("maç") for w in p)
               for p in previous_patterns):
        return facts
    rule = candidate.get("settlement") or {}
    if rule.get("kind") == "double_chance" and "beraberlik" in facts:
        alternative = any(k.endswith(" galibiyeti") for k in facts)
    elif rule.get("kind") in ("total_goals", "team_goals"):
        alternative = any(k.endswith("beklenen gol") for k in facts)
    else:
        alternative = False
    if not alternative:
        return facts
    return {k: v for k, v in facts.items()
            if not (k.startswith("Son maçlarda ") and v in ("3/3", "4/4", "5/5"))}


def _score_alternative(context, sources, evidence, candidate, previous_patterns):
    """Give the writer an independent, measured alternative to saturated goal briefs."""
    if not previous_patterns or (candidate.get("settlement") or {}).get("kind") not in ("total_goals", "team_goals"):
        return
    score = "seçimi destekleyen en olası skor"
    chance = "seçimin gerçekleşme olasılığı"
    if not (evidence.get(score) and evidence.get(chance) and "gerekce_3" in context):
        return
    if sources[2] not in sources[:2] and evidence_angle(sources[2]) != "goal_mean":
        return
    sources[2] = {score: evidence[score], chance: evidence[chance]}
    context["gerekce_3"] = {
        "İstatistik": sources[2],
        "Soru": (
            "Önce seçilen gol aralığının olasılığını ver, ardından bu aralığa uyan en olası skoru "
            "örnek olarak göster. Yüzde yalnızca gol seçimine ait. Skora olasılık atama. "
            "İki takımın adını kullan. Skor ev sahibi önce olacak şekilde aynen yazılmalı."
        ),
    }


def _vary_repeated_brief(context, previous_patterns):
    """Change the question before generation, without sharing stored prose."""
    first = context.get("gerekce_1", context)
    facts = first.get("İstatistik", {})
    if not previous_patterns:
        return
    if "gol beklentisi ve pazar sınırı" in facts and any("beklentisi" in p or "beklenen" in p for p in previous_patterns):
        first["Odak"] = "eşik"
        first["Soru"] = (
            "Takım veya maç adını kullan. Gol beklentisini verilen gol sınırıyla "
            "tek cümlede karşılaştır. Önce beklentiyi, sonra sınırı yaz. Ek yorum yapma."
        )
        return
    if evidence_angle(facts) == "team_range" and any("atma" in p and "fazla" in p for p in previous_patterns):
        first["Odak"] = "takım"
        first["Soru"] = "Modelin bu takım için belirtilen gol atma olasılığını yüzde kaç olarak hesapladığını yaz."
        return
    if (len(facts) == 2 and all(k.endswith(" galibiyeti") for k in facts)
            and any("galibiyet" in p and p.count("için") == 2 for p in previous_patterns)):
        first["Odak"] = "kazanan"
        first["Soru"] = "Modelin ev sahibi ve deplasman galibiyetlerine sırasıyla hangi yüzdelerde şans verdiğini belirt."
        return
    if evidence_angle(facts) == "goal_range" and any(
        "model" in p and "olasılıkla" in p and "toplam" in p for p in previous_patterns
    ):
        first["Odak"] = "sınır"
        first["Soru"] = "İki takımın maçının verilen toplam gol aralığında bitme ihtimalini yüzdeyle belirt."
        return
    if evidence_angle(facts) == "goal_range" and any(
        "model" in p and "sayısının" in p and "olmasına" in p for p in previous_patterns
    ):
        event, probability = next(iter(facts.items()))
        first["Yüzde konumu"] = "aralık"
        first["Soru"] = (
            f"İki takımı an. Maçta {event} çıkması için modelin verdiği {probability} "
            "olasılığı rakamla ve bir kez belirt. Modelin tahminini etken fiille aktar."
        )
        return
    if evidence_angle(facts) == "goal_range" and any(
        p[:2] == ("sayı", "olasılıkla") for p in previous_patterns
    ):
        event, probability = next(iter(facts.items()))
        if any("toplam" in p and "gol" in p and p[-1:] == ("sayı",) for p in previous_patterns):
            first["Yüzde konumu"] = "model"
            first["Soru"] = (
                f"Modelin bu maçta toplam gol sayısının {event[7:-4]} olmasına {probability} ihtimal verdiğini anlat. "
                "Model özne olsun. Her iki kulübü an. Yüzdeyi yalnız rakamla bir kez yaz."
            )
            return
        first["Yüzde konumu"] = "son"
        first["Soru"] = (
            f"İki takımın adını ver. Maçta '{event}' görülmesi için hesaplanan ihtimali "
            f"isim cümlesiyle anlat. Cümleyi {probability} ile bitir."
        )
    elif "beraberlik" in facts and any(
        "galibiyeti" in p and "beraberlik" in p for p in previous_patterns
    ):
        details = ", ".join(f"{label} {value}" for label, value in facts.items())
        first["Soru"] = (
            f"Şu olasılıkları sırayla karşılaştır: {details}. Takımın tam adı ve 'için' ile başla. "
            "İlk yüzdeden sonra virgül koy ve 'ise' bağlacını ikinci yüzdenin hemen önüne koy. "
            "Puan ya da iki sonuç hakkında açıklama ekleme."
        )


def _timed_nvidia_reason(context, provider):
    """Retry only a transport timeout, keeping the same isolated evidence."""
    budget = int(provider.get("reason_timeout_seconds", provider.get("request_timeout_seconds", 90)))
    windows = (60, budget - 60) if budget >= 120 else (budget,)
    started = time.monotonic()
    for attempt, window in enumerate(windows, 1):
        try:
            lines = _write_nvidia_reason(context, {**provider, "reason_timeout_seconds": window})
        except MatchAnalysisAIError as exc:
            if not isinstance(exc.__cause__, requests.ReadTimeout):
                raise
            if attempt == len(windows):
                raise MatchAnalysisAIError(
                    f"Nemotron Super {attempt} istekte zaman aşımına uğradı "
                    f"({time.monotonic() - started:.1f} sn)."
                ) from exc
            continue
        return lines, attempt - 1, round(time.monotonic() - started, 1)


def _complete_nvidia_coupons(
    payload: Any, allowed: dict[str, dict[str, Any]], legs: int, model: str,
    evidence: dict[str, dict[str, str]], valid_pairs: list[dict[str, Any]],
    provider: dict[str, Any], previous_patterns: list[tuple[str, ...]],
) -> list[dict[str, Any]]:
    """Accept only complete, reasoned NIM picks. Never substitute a model candidate."""
    if not isinstance(payload, dict) or set(payload) != {"balanced", "mixed"}:
        raise ValueError("balanced ve mixed seçim listeleri gerekli.")
    used: set[tuple[int, str]] = set()
    options = []
    team_names = {
        name for item in allowed.values() if " – " in item["match"]
        for name in item["match"].split(" – ") if len(name) > 2
    }
    result: dict[str, dict[str, Any]] = {}
    refs: dict[str, list[str]] = {"balanced": [], "mixed": []}
    for variant in ("balanced", "mixed"):
        picks = payload[variant]
        if not isinstance(picks, list) or len(picks) != legs:
            raise ValueError(f"{variant} kuponunda tam {legs} seçim olmalı.")
        selected = []
        matches: set[int] = set()
        for ref in picks:
            if not isinstance(ref, str):
                raise ValueError("Her seçim bir aday kodu olmalı.")
            candidate = allowed.get(ref)
            if not candidate:
                raise ValueError("Sadece listedeki candidate_id değerleri kullanılmalı.")
            if candidate["probability"] < NVIDIA_MIN_PROBABILITY:
                raise ValueError(f"{ref} NVIDIA olasılık sınırının altında.")
            if variant not in coupon_variants_for_market(candidate):
                raise ValueError(f"{ref} için {variant} izni yok. eligible_variants alanını kontrol et.")
            key = coupon_market_key(candidate["match_id"], candidate["market"])
            if key in used:
                raise ValueError(f"{ref} aynı maç ve pazarı tekrarlıyor.")
            if key[0] in matches:
                raise ValueError(f"{ref} ile aynı kuponda maç tekrarlanıyor.")
            used.add(key)
            matches.add(key[0])
            refs[variant].append(ref)
            selected.append(candidate | {"status": "pending"})
        result[variant] = {"variant": variant, "picks": selected, "ai_model": model}
    issue = _coupon_order_error(result["balanced"], result["mixed"])
    if issue:
        raise ValueError(issue)
    if not any(all(set(refs[v]) == set(pair[v]) for v in refs) for pair in valid_pairs):
        raise ValueError("Seçimler aynı doğrulanmış kupon çiftine ait olmalı.")
    # Reject incomplete or ineligible pairs before starting any writing calls.
    # Allocate the evidence only among actual picks, not discarded candidates.
    angles = {}
    picks = [(ref, candidate) for variant, group in refs.items()
             for ref, candidate in zip(group, result[variant]["picks"])]
    plans = pair_writing_plans([
        (candidate, _fresh_evidence(candidate, evidence[ref], previous_patterns))
        for ref, candidate in picks
    ], legs)
    comparisons = 0
    for (ref, selected_pick), (context, sources) in zip(picks, plans):
        _score_alternative(context, sources, evidence[ref], selected_pick, previous_patterns)
        _vary_repeated_brief(context, previous_patterns)
        if "beraberlik" in sources[0] and len(sources[0]) == 2:
            if comparisons % 2:
                first = context.get("gerekce_1", context)
                first["Odak"] = "dağılım"
                first["Soru"] = (
                    "Modelin bu takım için iki sonuca verdiği şansı belirtilen sırada yaz. "
                    "Model özne olsun. Takım adından sonra için kullan. İkinci yüzdeden sonra "
                    "şans veriyor diye bitir. Puan hakkında ek açıklama yapma."
                )
            comparisons += 1
    jobs = [(ref, candidate, sources, context)
            for (ref, candidate), (context, sources) in zip(picks, plans)]
    # Keep successful replies while a stalled writer reconnects.
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = [pool.submit(_timed_nvidia_reason, ctx, provider) for _, _, _, ctx in jobs]
        for (ref, candidate, sources, brief), reply in zip(jobs, replies):
            try:
                alternatives, retries, duration = reply.result()
                candidate["nvidia_read_retries"] = retries
                candidate["nvidia_writer_seconds"] = duration
            except (MatchAnalysisAIError, ValueError) as exc:
                for pending in replies:
                    pending.cancel()
                raise ValueError(f"{ref} için NVIDIA gerekçe yazamadı. {exc}") from exc
            other_names = team_names.difference(candidate["match"].split(" – "))
            # Choose only verbatim prose from this pick's single writing response.
            # No repair prompt, local template or replacement selection.
            issues = {}
            choices = []
            for rank, (line, facts) in enumerate(zip(alternatives, sources), 1):
                try:
                    reason = checked_coupon_reason(line, candidate, facts)
                except ValueError as exc:
                    issues[rank] = str(exc)
                    continue
                if candidate["settlement"] and " – " in candidate["match"] and not any(
                    re.search(rf"(?<!\w){re.escape(name)}(?!\w)", reason, re.I)
                    for name in candidate["match"].split(" – ")
                ):
                    issues[rank] = "Gerekçede maçtaki takımlardan birinin adı bulunmalı."
                    continue
                if any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", reason, re.I) for name in other_names):
                    issues[rank] = "Gerekçede başka bir maçtan takım var."
                    continue
                pattern = reason_pattern(reason, candidate["match"])
                if repeated_pattern(pattern, previous_patterns):
                    issues[rank] = "Gerekçe geçmişteki bir seçimi aynı kalıpla tekrarlıyor."
                    continue
                if not any(pattern == item[2] for item in choices):
                    angles[len(options), rank] = evidence_angle(facts)
                    choices.append((rank, reason, pattern))
                else:
                    issues[rank] = "Aynı yanıttaki önceki öneriyi tekrarlıyor."
            if not choices:
                issue = " ".join(f"{n}. öneri: {why}" for n, why in issues.items()) or "NVIDIA seçim gerekçesi göndermedi."
                raise ValueError(f"{ref} ({brief['Maç']}, {candidate['market']}): {issue}")
            candidate["nvidia_draft_issues"] = issues
            options.append(choices)
    chosen = _distinct_reasons(options, angles)
    for index, (_, candidate, _, _) in enumerate(jobs):
        candidate["nvidia_reason_rank"], candidate["ai_reason"] = chosen[index]
        # Do not count a valid draft displaced by a different pick as invalid.
        issues = candidate.pop("nvidia_draft_issues")
        candidate["nvidia_first_valid"] = 1 not in issues
        if chosen[index][0] != 1:
            candidate["nvidia_skipped"] = [
                issues.get(n, "Geçerliydi, kuponlarda veri veya cümle tekrarını önlemek için kullanılmadı.")
                for n in range(1, chosen[index][0])
            ]
            candidate["nvidia_first_issue"] = candidate["nvidia_skipped"][0]
    return [result["balanced"], result["mixed"]]


def _parse_coupon_response(raw: str) -> Any:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("Yanıt geçerli JSON olmalı.") from exc


def generate_ai_coupon_variants(
    context: dict[str, Any],
    *,
    api_key: str,
    model: str = "gemini-3.8-flash",
    fallback_providers: list[dict[str, Any]] | None = None,
    reason_history: Callable[[], list[tuple[str, str]]] | None = None,
) -> list[dict[str, Any]]:
    """Compose balanced and mixed coupons by interpreting cached commentary."""
    matches = context.get("matches")
    if not isinstance(matches, list) or not matches:
        raise MatchAnalysisAIError("Kupon için önceden hazırlanmış maç yorumları bulunamadı.")
    excluded_markets = {
        coupon_market_key(match_id, market)
        for match_id, market in context.get("excluded_markets", [])
    }
    minimum_odds = context.get("minimum_odds")
    allowed: dict[str, dict[str, Any]] = {}
    evidence: dict[str, dict[str, str]] = {}
    seen_ids: set[str] = set()
    compact_matches: list[dict[str, Any]] = []
    for match in matches:
        if not isinstance(match, dict):
            continue
        markets = match.get("markets")
        if not isinstance(markets, list):
            continue
        valid_markets: list[dict[str, Any]] = []
        for market in markets:
            if not isinstance(market, dict):
                continue
            candidate_id = str(market.get("candidate_id", ""))
            try:
                probability = float(market.get("probability"))
            except (TypeError, ValueError):
                continue
            if (
                not candidate_id
                or not math.isfinite(probability)
                or not 0 < probability < 1
                or candidate_id in seen_ids
                or not coupon_price_eligible(market.get("iddaa_odds"), minimum_odds)
            ):
                continue
            normalized = {
                "candidate_id": candidate_id,
                "match_id": int(match["match_id"]),
                "match": str(match.get("match", ""))[:180],
                "market": str(market.get("market", ""))[:120],
                "market_family": str(market.get("market_family", ""))[:40],
                "probability": probability,
                "iddaa_odds": market.get("iddaa_odds"),
                "reason": str(market.get("reason", ""))[:300],
                "settlement": market.get("settlement"),
                "profiles": [
                    str(profile)
                    for profile in market.get("profiles", [])
                    if profile in {"low", "medium"}
                ],
            }
            if coupon_market_key(normalized["match_id"], normalized["market"]) in excluded_markets:
                continue
            variants = coupon_variants_for_market(normalized)
            if not variants:
                continue
            # Keep the full database identifier server-side. Short references are
            # easier for providers to reproduce than a match ID and hex digest.
            ref = f"C{len(allowed) + 1}"
            seen_ids.add(candidate_id)
            allowed[ref] = normalized
            evidence[ref] = {
                label: value for label, value in (market.get("evidence") or {}).items()
                if isinstance(value, str) and label not in ("M", "F")
            }
            valid_markets.append({
                "candidate_id": ref,
                "eligible_variants": variants,
                "market": normalized["market"],
                "probability": probability,
                "iddaa_odds": normalized["iddaa_odds"],
                "market_family": normalized["market_family"],
                "reason": normalized["reason"],
            })
        if valid_markets:
            compact_matches.append(
                {
                    "match_id": int(match["match_id"]),
                    "match": str(match.get("match", ""))[:180],
                    "kickoff": str(match.get("kickoff", ""))[:40],
                    # This is already saved commentary; the prompt forbids rewriting it.
                    "existing_commentary": str(match.get("commentary", ""))[:1800],
                    "commentary_odds_current": bool(match.get("commentary_odds_current")),
                    "odds_captured_at": match.get("odds_captured_at"),
                    "current_iddaa_quote_available": bool(
                        match.get("current_iddaa_quote_available")
                    ),
                    "available_ai_and_model_selections": valid_markets,
                }
            )
    requested_legs = int(context.get("requested_legs", 2))
    if len(allowed) < requested_legs:
        raise MatchAnalysisAIError(
            "Mevcut kuponlarla aynı maç-pazar çiftini tekrarlamadan yeterli seçim yok."
        )

    request_context = {
        "coupon_date": str(context.get("coupon_date", "")),
        "requested_legs": requested_legs,
        "minimum_odds": minimum_odds,
        "matches": compact_matches,
        "historical_coupon_performance": context.get("historical_performance") or [],
    }
    instructions = (
        "Yalnızca bu JSON içindeki maç yorumlarını, model marketlerini, İddaa oranlarını ve geçmiş kupon "
        "performans özetini kullan. Her yorumun senaryosunu oku; available_ai_and_model_selections "
        "içindeki marketleri bu senaryoya ve kayıtlı model olasılıklarına göre değerlendirip kuponları "
        "oluştur. Mevcut maç yorumlarını yeniden yazma veya değiştirme. commentary_odds_current false "
        "veya current_iddaa_quote_available false ise yorumdaki eski oran bilgisini tamamen yok say; "
        "oran için yalnızca ilgili seçimin iddaa_odds değerini ve odds_captured_at kayıt zamanını "
        "dikkate al. iddaa_odds null ise oran yorumu yapma. Oranları model olasılığı yerine kullanma. "
        "minimum_odds her seçim için alt sınırdır. "
        "Oran, haber, sakatlık, oyuncu ya da yeni olasılık uydurma. Model olasılığını listedeki değerle "
        "aynen kullan. Sadece available_ai_and_model_selections listesindeki "
        "candidate_id değerlerini aynen kullan; sadece eligible_variants içinde belirtilen "
        "kupon türüne seçim yap. Yeni market veya maç ekleme. Tam iki farklı kupon "
        "üret: variant değerleri balanced ve mixed olsun. Her kupon tam requested_legs "
        "seçim içersin; bir kuponda her match_id en fazla bir defa kullanılsın. Kuponların seçim "
        "kombinasyonları birbirinden farklı olsun ve iki kupon arasında aynı maçın aynı marketini "
        "tekrarlama. En yüksek model olasılıklı seçimlere balanced kuponunda öncelik ver. "
        "mixed için farklı, güçlü alternatifler seç. Her kupon için seçimlerin probability "
        "değerlerini çarp. balanced çarpımı mixed çarpımından düşük olamaz. "
        "Tüm seçimlerde iddaa_odds varsa ayrıca her kuponun oranlarını çarp. "
        "balanced toplam oranı mixed toplam oranını aşamaz. Olasılıklar yakınsa "
        "balanced için düşük, mixed için yüksek oranı tercih et. İki koşulu birlikte doğrula. "
        "Geçmiş performans özetinde "
        "en az 10 sonucu bulunan market ailelerini karşılaştır; yakın model olasılıklarında "
        "daha yüksek gözlenen tutma oranlı aileyi tercih et. "
        "Kesinlik veya kazanç vaadi kullanma. Sadece geçerli JSON döndür. "
        f"Her kupona tam {requested_legs} farklı maç seç. Toplam {2 * requested_legs} farklı "
        "candidate_id kullan. Ek seçenek veya yedek verme. Şablondaki her alanı doldur. "
    )
    provider_configs = [
        {
            "provider": "google",
            "name": "Google Gemini",
            "api_key": api_key,
            "model": model,
        },
        *(fallback_providers or []),
    ]
    provider_errors: list[str] = []
    payload: Any = None
    selected_model = model
    for provider_config in provider_configs:
        provider_key = str(provider_config.get("api_key", ""))
        if not provider_key:
            continue
        provider_name = str(
            provider_config.get("name", provider_config.get("provider", "AI"))
        )
        provider_model = str(provider_config.get("model", model))
        nvidia = provider_config.get("base_url") == NVIDIA_API_URL or provider_name == "NVIDIA NIM"
        selected_model = f"{provider_name}: {provider_model}"[:100]
        prompt = request_context
        task = (
            "balanced seçimleri en az 0.55, mixed seçimleri en az 0.50 model olasılıklı olsun. "
            "mixed seçiminde yorumla uyumlu "
            "farklı olasılık profillerini değerlendir. "
            "Her seçime mevcut yoruma dayalı kısa reason ver. Olasılık ve yüzde yazma. "
        )
        sample = {"candidate_id": "<listedeki kimlik>", "reason": "<kısa gerekçe>"}
        if nvidia:
            # Apply the same policy when NIM is reached after a provider failure.
            nim_allowed = {
                ref: item for ref, item in allowed.items()
                if evidence[ref] and item["probability"] >= NVIDIA_MIN_PROBABILITY
            }
            balanced_count, _, capacity = coupon_capacity(nim_allowed.values())
            if balanced_count < requested_legs or capacity < 2 * requested_legs:
                provider_errors.append(
                    f"NVIDIA için en az %{NVIDIA_MIN_PROBABILITY * 100:.0f} olasılıklı, "
                    "doğrulanmış verisi olan yeterli farklı seçim yok. Otomatik tamamlama yapılmadı."
                )
                continue
            valid_pairs = _nvidia_pairs(nim_allowed, requested_legs)
            if not valid_pairs:
                provider_errors.append(
                    "NVIDIA için oran ve olasılık koşullarını birlikte sağlayan kupon çifti "
                    "bulunamadı. Otomatik tamamlama yapılmadı."
                )
                continue
            # Keep historical text and fixture names out of every provider prompt.
            previous_patterns = [
                reason_pattern(reason, fixture) for reason, fixture in (reason_history() if reason_history else [])
                if reason
            ]
            offered = {ref for pair in valid_pairs for refs in pair.values() for ref in refs}
            task = (
                "Maç verileri, İddaa oranları ve model olasılıklarını incele. valid_pairs "
                "listesinden en iyi desteklenen TEK satırı seç. balanced ve mixed için tüm "
                "aday kodlarını aynı sırayla yaz. Yalnızca selections alanını döndür."
            )
            choices = []
            for match in compact_matches:
                options = []
                for option in match["available_ai_and_model_selections"]:
                    ref = option["candidate_id"]
                    if ref not in offered:
                        continue
                    options.append({
                        "candidate_id": ref, "pazar": option["market"], "İddaa oranı": option["iddaa_odds"],
                        "olasılık": round(option["probability"], 5), "veriler": evidence[ref],
                    })
                if options:
                    choices.append({"maç": match["match"], "seçenekler": options})
            # Every permitted output spells out every pick. There is no pair ID
            # that could be expanded locally to supply missing selections.
            lines = [
                "balanced=" + ",".join(pair["balanced"]) + "|mixed=" + ",".join(pair["mixed"])
                for pair in valid_pairs
            ]
            prompt = {
                "requested_legs": requested_legs, "minimum_odds": minimum_odds,
                "maçlar": choices, "valid_pairs": lines,
            }
            selection_schema = {
                "type": "object", "required": ["selections"],
                "properties": {"selections": {"type": "string", "enum": lines}},
            }
        output_shape = {"coupons": [
            {"variant": variant, "picks": [sample] * requested_legs}
            for variant in ("balanced", "mixed")
        ]}
        provider_instructions = task if nvidia else instructions + task + json.dumps(output_shape, ensure_ascii=False)
        try:
            raw = generate_match_analysis(
                prompt,
                api_key=provider_key,
                model=provider_model,
                instructions_override=provider_instructions,
                json_mode=True,
                max_output_tokens=int(provider_config.get("max_output_tokens", 4096)),
                provider=str(provider_config.get("provider", "google")),
                base_url=provider_config.get("base_url"),
                strict_json_schema=nvidia or bool(provider_config.get("strict_json_schema")),
                response_schema=selection_schema if nvidia else None,
                reasoning_effort=provider_config.get("reasoning_effort"),
                extra_body=provider_config.get("extra_body"),
                request_timeout_seconds=int(
                    provider_config.get("request_timeout_seconds", 30)
                ),
            )
            try:
                payload = _parse_coupon_response(raw)
                if nvidia:
                    if not isinstance(payload, dict) or set(payload) != {"selections"} or payload["selections"] not in lines:
                        raise ValueError("NVIDIA seçim kodlarını tek geçerli satır olarak göndermedi.")
                    payload = {
                        group: codes.split(",")
                        for group, codes in (part.split("=") for part in payload["selections"].split("|"))
                    }
                    return _complete_nvidia_coupons(
                        payload, nim_allowed, requested_legs, selected_model, evidence, valid_pairs, provider_config,
                        previous_patterns,
                    )
            except ValueError as exc:
                if not nvidia:
                    raise
                raise MatchAnalysisAIError(
                    f"NVIDIA yanıtı geçersiz. {exc} Düzeltme istenmedi. Otomatik tamamlama yapılmadı."
                ) from exc
            if not isinstance(payload, dict) or not isinstance(
                payload.get("coupons"), list
            ):
                raise MatchAnalysisAIError(
                    f"{provider_name} kupon alternatiflerini geçerli JSON listesi olarak döndürmedi."
                )
            if provider_name != "Google Gemini":
                print(f"AI coupons generated using fallback provider: {provider_name}")
            break
        except (MatchAnalysisAIError, ValueError) as exc:
            provider_errors.append(f"{provider_name}: {exc}")
            payload = None
    if payload is None:
        if not provider_errors:
            raise MatchAnalysisAIError(
                "AI kuponu için Google, Groq veya NVIDIA API anahtarı yapılandırılmamış."
            )
        raise MatchAnalysisAIError(
            "Yapılandırılmış yapay zekâ sağlayıcılarının hiçbiri kupon üretemedi. "
            + " | ".join(provider_errors)
        )

    coupons = payload.get("coupons")
    if not isinstance(coupons, list):
        raise MatchAnalysisAIError("Yapay zekâ kupon alternatiflerini liste olarak döndürmedi.")
    expected_variants = {"balanced", "mixed"}
    variant_order = ("balanced", "mixed")
    variants_by_name: dict[str, dict[str, Any]] = {}
    for coupon in coupons:
        if isinstance(coupon, dict):
            variant = str(coupon.get("variant", "")).strip()
            if variant in expected_variants and variant not in variants_by_name:
                variants_by_name[variant] = coupon

    fallback_pool: dict[str, list[dict[str, Any]]] = {}
    for variant in variant_order:
        fallback_pool[variant] = sorted(
            [item for item in allowed.values() if variant in coupon_variants_for_market(item)],
            key=(
                (lambda item: -float(item["probability"]))
                if variant == "balanced"
                else (lambda item: abs(float(item["probability"]) - 0.60))
            ),
        )
        if len({item["match_id"] for item in fallback_pool[variant]}) < requested_legs:
            raise MatchAnalysisAIError(
                f"Bugünkü kayıtlı kuponlardaki maç-pazar seçimlerini tekrarlamadan "
                f"{variant} profili için {requested_legs} farklı maçta yeterli model tahmini yok."
            )

    preferred: dict[str, dict[str, str]] = {variant: {} for variant in variant_order}
    for variant in variant_order:
        ai_picks = variants_by_name.get(variant, {}).get("picks", [])
        if not isinstance(ai_picks, list):
            continue
        for pick in ai_picks:
            if not isinstance(pick, dict):
                continue
            ref = str(pick.get("candidate_id", "")).strip()
            candidate = allowed.get(ref)
            reason = str(pick.get("reason") or "").strip()
            if candidate and reason and variant in coupon_variants_for_market(candidate):
                preferred[variant][ref] = reason[:300]

    # Every balanced option is also eligible for mixed. Using the only market
    # on a fixture removes that fixture entirely from the second coupon.
    markets: dict[int, set[str]] = {}
    for item in fallback_pool["mixed"]:
        mid, market = coupon_market_key(item["match_id"], item["market"])
        markets.setdefault(mid, set()).add(market)
    single_budget = len(markets) - requested_legs
    reserved = {
        coupon_market_key(allowed[ref]["match_id"], allowed[ref]["market"])
        for ref in preferred["mixed"]
    }
    used: set[tuple[int, str]] = set()
    validated: list[dict[str, Any]] = []
    for variant in variant_order:
        pool = fallback_pool[variant]
        if variant == "balanced":
            # Avoid consuming a valid mixed choice when filling a missing leg.
            pool = sorted(pool, key=lambda p: coupon_market_key(p["match_id"], p["market"]) in reserved)
        reasons = {allowed[ref]["candidate_id"]: text for ref, text in preferred[variant].items()}
        ordered = [allowed[ref] for ref in preferred[variant]] + pool
        selected: list[dict[str, Any]] = []
        selected_matches: set[int] = set()
        for candidate in ordered:
            key = coupon_market_key(candidate["match_id"], candidate["market"])
            mid = key[0]
            if mid in selected_matches or key in used:
                continue
            if variant == "balanced" and len(markets[mid]) == 1:
                if single_budget <= 0:
                    continue
                single_budget -= 1
            reason = reasons.get(candidate["candidate_id"])
            if not reason:
                reason = AUTO_COMPLETION_REASON
                if candidate.get("reason"):
                    reason += " " + candidate["reason"]
            selected.append(
                candidate | {
                    "ai_reason": coupon_reason(reason, candidate["probability"])[:300],
                    "status": "pending",
                }
            )
            selected_matches.add(mid)
            used.add(key)
            if len(selected) == requested_legs:
                break
        if len(selected) != requested_legs:
            raise MatchAnalysisAIError(
                "Yapay zekâ geçersiz veya birbirini tekrarlayan kuponlar döndürdü; "
                "aynı maçın aynı marketini ayıracak yeterli farklı model seçeneği bulunamadı."
            )
        validated.append({"variant": variant, "picks": selected, "ai_model": selected_model})

    # Only non-NIM providers may have automatically filled slots. Try exchanging
    # two such slots on the same fixture without moving a provider's own pick.
    balanced, mixed = validated
    issue = _coupon_order_error(balanced, mixed)
    if issue:
        for i, left in enumerate(balanced["picks"]):
            if not left["ai_reason"].startswith(AUTO_COMPLETION_REASON):
                continue
            for j, right in enumerate(mixed["picks"]):
                if (right["match_id"] != left["match_id"]
                        or not right["ai_reason"].startswith(AUTO_COMPLETION_REASON)
                        or "balanced" not in coupon_variants_for_market(right)):
                    continue
                balanced["picks"][i], mixed["picks"][j] = right, left
                if not _coupon_order_error(balanced, mixed):
                    return validated
                balanced["picks"][i], mixed["picks"][j] = left, right
        if any("balanced" not in coupon_variants_for_market(pick) for pick in mixed["picks"]):
            raise MatchAnalysisAIError(
                f"{issue} "
                "Dengeli seçim sınırını korumak için kuponlar kaydedilmedi."
            )
        if _coupon_order_error(mixed, balanced):
            raise MatchAnalysisAIError(
                "Dengeli ve Karma kuponlar olasılık ve toplam oran koşullarını birlikte "
                "sağlamadığı için kaydedilmedi."
            )
        return [mixed | {"variant": "balanced"}, balanced | {"variant": "mixed"}]
    return validated


def check_nvidia_coupons(provider: dict[str, Any]) -> int:
    """Run only NIM on two synthetic fixtures, without using the persistence layer."""
    matches = [
        {
            "match_id": i,
            "match": f"Test {i} A – Test {i} B",
            "commentary": "Ev ekibi yenilmeyebilir. İki takım da gol bulabilir.",
            "markets": [
                {
                    "candidate_id": f"{i}-{family}",
                    "market": market,
                    "market_family": family,
                    "evidence": {
                        "seçimin gerçekleşme olasılığı": f"%{100 * probability:.0f}",
                        "ev sahibinin beklenen golü": "1,10",
                    },
                    "probability": probability,
                    "profiles": ["low" if probability > 0.72 else "medium"],
                }
                for market, family, probability in (
                    ("1X", "double_chance", 0.63),
                    ("Karşılıklı gol · Var", "btts", 0.74),
                )
            ],
        }
        for i in (1, 2)
    ]
    variants = generate_ai_coupon_variants(
        {"matches": matches, "requested_legs": 2}, api_key="", fallback_providers=[provider]
    )
    return sum(
        not pick["ai_reason"].startswith(AUTO_COMPLETION_REASON)
        for variant in variants for pick in variant["picks"]
    )


def _market_family(market: str) -> str:
    label = market.casefold()
    if label.startswith("tam skor"):
        return "score"
    if "karşılıklı gol" in label:
        return "btts"
    if "kazanır ve" in label:
        return "combined"
    if label in {"1x", "x2", "12"}:
        return "double_chance"
    if "gol" in label and any(
        line in label for line in ("0,5", "1,5", "2,5", "3,5", "4,5")
    ):
        if label.startswith(("0,5 ", "1,5 ", "2,5 ", "3,5 ", "4,5 ")):
            return "total_goals"
        return "team_goals"
    return "match_result"
