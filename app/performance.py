"""Prediction performance data, metrics and Streamlit screen."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from app.components.data import get_db
from app.metrics import _expected_calibration_error
from app.market_mapping import iddaa_fair_probabilities

ISTANBUL = ZoneInfo("Europe/Istanbul")


@st.cache_data(ttl=900, show_spinner="Tahmin performansı yükleniyor…")
def load_evaluated_prediction_filter_options() -> dict[str, Any]:
    """Load compact date, model, and league options for the performance filters."""
    rows = get_db().rpc("evaluated_prediction_filter_options")
    return rows[0] if rows else {}


@st.cache_data(ttl=900, show_spinner="Tahmin performansı yükleniyor…")
def load_evaluated_prediction_results(
    start_day: date,
    end_day: date,
    model_version: str | None = None,
    league_ids: tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Read only evaluated forecasts matching the selected filters."""
    if start_day > end_day:
        raise ValueError("Performance start date must not be after end date")
    start = datetime.combine(start_day, time.min, tzinfo=ISTANBUL).astimezone(
        timezone.utc
    )
    end = datetime.combine(
        end_day + timedelta(days=1), time.min, tzinfo=ISTANBUL
    ).astimezone(timezone.utc)
    filters: dict[str, str | int] = {
        "match_date": f"gte.{start.isoformat()}",
        "and": f"(match_date.lt.{end.isoformat()})",
    }
    if model_version is not None:
        filters["model_version"] = f"eq.{model_version}"
    if league_ids is not None:
        normalized_ids = tuple(sorted({int(value) for value in league_ids}))
        if not normalized_ids:
            return []
        filters["league_id"] = (
            f"eq.{normalized_ids[0]}"
            if len(normalized_ids) == 1
            else f"in.({','.join(map(str, normalized_ids))})"
        )
    records = get_db().select_all(
        "evaluated_prediction_results",
        columns=(
            "prediction_id,match_id,match_date,predicted_at,model_version,actual_result,was_correct,brier_score,"
            "league_id,league_name,season,"
            "prob_home_win,prob_draw,prob_away_win,prob_over_2_5,over_2_5_actual,"
            "over_2_5_was_correct,over_2_5_brier_score,prob_btts,btts_actual,"
            "btts_was_correct,btts_brier_score,market_probabilities,market_performance"
        ),
        filters=filters,
        order="match_date.asc,match_id.asc,predicted_at.asc,prediction_id.asc",
    )
    return records


@st.cache_data(ttl=900, max_entries=8, show_spinner="Tahmin öncesi IdDaa oranları yükleniyor…")
def load_iddaa_market_history(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Load historical odds only when the user asks for the market comparison."""
    match_ids = sorted(
        {int(row["match_id"]) for row in records if row.get("match_id") is not None}
    )
    quotes_by_match: dict[int, list[tuple[pd.Timestamp, dict[str, Any]]]] = {}
    db = get_db()
    try:
        for offset in range(0, len(match_ids), 100):
            batch = match_ids[offset : offset + 100]
            quotes = db.select_all(
                "odds_quote_history",
                columns="match_id,odds,captured_at",
                filters={
                    "bookmaker": "eq.iddaa.com",
                    "match_id": f"in.({','.join(map(str, batch))})",
                },
                order="match_id.asc,captured_at.asc,id.asc",
            )
            for quote in quotes:
                captured_at = pd.to_datetime(
                    quote.get("captured_at"), utc=True, errors="coerce"
                )
                if pd.isna(captured_at):
                    continue
                quotes_by_match.setdefault(int(quote["match_id"]), []).append(
                    (captured_at, quote.get("odds") or {})
                )
    except Exception:
        return [
            row | {"iddaa_market_probs": {}} for row in records
        ], False

    enriched: list[dict[str, Any]] = []
    for row in records:
        record = row | {"iddaa_market_probs": {}}
        predicted_at = pd.to_datetime(
            record.get("predicted_at"), utc=True, errors="coerce"
        )
        if not pd.isna(predicted_at):
            candidates = quotes_by_match.get(int(record["match_id"]), [])
            for captured_at, payload in reversed(candidates):
                if captured_at <= predicted_at:
                    record["iddaa_market_probs"] = iddaa_fair_probabilities(payload)
                    break
        enriched.append(record)
    return enriched, True


@st.cache_data(ttl=900, max_entries=8, show_spinner="Tahmin anındaki oranlar doğrulanıyor…")
def load_snapshot_prices(keys: tuple[tuple[int, str], ...]) -> dict[tuple[int, str], dict[str, list[float]]]:
    """Rebuild comparable prices only from the exact fixture and capture used by the model."""
    prices = {}
    db = get_db()
    for offset in range(0, len(keys), 80):
        batch = set(keys[offset : offset + 80])
        ids = sorted({str(match_id) for match_id, _ in batch})
        timestamps = sorted({timestamp for _, timestamp in batch})
        quotes = db.select_all(
            "odds_quote_history",
            columns="match_id,captured_at,odds",
            filters={
                "bookmaker": "eq.iddaa.com",
                "match_id": f"in.({','.join(ids)})",
                "captured_at": f"in.({','.join(timestamps)})",
            },
            order="id.asc",
        )
        # Two IN clauses also return cross-pairs. Never use another poll's price.
        for quote in quotes:
            key = (int(quote["match_id"]), quote["captured_at"])
            if key in batch:
                prices[key] = iddaa_fair_probabilities(quote["odds"])
    return prices


@st.cache_data(ttl=900, max_entries=8, show_spinner="Zaman damgalı tahminler yükleniyor…")
def load_forecast_evaluation_results(
    start_day: date,
    end_day: date,
    model_version: str | None = None,
    league_ids: tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Load completed forecasts, retaining only non-future quote references."""
    if start_day > end_day:
        raise ValueError("Performance start date must not be after end date")
    start = datetime.combine(start_day, time.min, tzinfo=ISTANBUL).astimezone(timezone.utc)
    end = datetime.combine(end_day + timedelta(days=1), time.min, tzinfo=ISTANBUL).astimezone(timezone.utc)
    filters: dict[str, str | int] = {
        "match_date": f"gte.{start.isoformat()}",
        "and": f"(match_date.lt.{end.isoformat()})",
    }
    if model_version is not None:
        filters["model_version"] = f"eq.{model_version}"
    if league_ids is not None:
        normalized_ids = tuple(sorted({int(value) for value in league_ids}))
        if not normalized_ids:
            return []
        filters["league_id"] = (
            f"eq.{normalized_ids[0]}"
            if len(normalized_ids) == 1
            else f"in.({','.join(map(str, normalized_ids))})"
        )
    records = get_db().select_all(
        "forecast_evaluation_results",
        columns=(
            "match_id,model_version,horizon_key,captured_at,predicted_at,match_date,lead_minutes,"
            "odds_captured_at,league_id,league_name,season,actual_result,"
            "over_2_5_actual,btts_actual,prob_home_win,prob_draw,prob_away_win,prob_over_2_5,prob_btts"
        ),
        filters=filters,
        order="match_date.asc,match_id.asc,model_version.asc,horizon_key.asc",
    )
    for record in records:
        odds_at = pd.to_datetime(record.get("odds_captured_at"), utc=True, errors="coerce")
        prediction_at = pd.to_datetime(record.get("predicted_at"), utc=True, errors="coerce")
        if pd.isna(odds_at) or pd.isna(prediction_at) or odds_at > prediction_at:
            record["odds_captured_at"] = None
    return records


def _brier(probabilities: list[float], actual: int) -> float:
    """Binary Brier uses one event, multiclass Brier sums all outcomes."""
    if len(probabilities) == 2:
        return (probabilities[0] - float(actual == 0)) ** 2
    return sum((p - float(i == actual)) ** 2 for i, p in enumerate(probabilities))


@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def model_vs_iddaa_rows(records: list[dict[str, Any]]) -> tuple[pd.DataFrame, int]:
    """Compare model and de-vig IdDaa probabilities on identical observations."""
    definitions = {
        "Maç sonucu (1X2)": (("prob_home_win", "prob_draw", "prob_away_win"), "actual_result"),
        "Toplam gol 2,5 üst": (("prob_over_2_5",), "over_2_5_actual"),
        "Karşılıklı gol (KG Var)": (("prob_btts",), "btts_actual"),
    }
    observations: dict[str, list[tuple[list[float], list[float], int]]] = {key: [] for key in definitions}
    matched_matches: set[int] = set()
    for record in records:
        market_probs = record.get("iddaa_market_probs") or {}
        actual_result = str(record.get("actual_result") or "").casefold()
        actual_result = {"home": "home_win", "1": "home_win", "away": "away_win", "2": "away_win", "x": "draw"}.get(actual_result, actual_result)
        for market, (model_fields, actual_field) in definitions.items():
            market_odds = market_probs.get(market)
            if market == "Maç sonucu (1X2)" and market_odds is None:
                market_odds = market_probs.get("1X2")
            if not isinstance(market_odds, list):
                continue
            try:
                market_odds = [float(value) for value in market_odds]
                if len(model_fields) > 1:
                    model = [float(record.get(field)) for field in model_fields]
                    actual_index = ("home_win", "draw", "away_win").index(actual_result)
                else:
                    probability = float(record.get(model_fields[0]))
                    model = [probability, 1 - probability]
                    actual = record.get(actual_field)
                    if not isinstance(actual, bool):
                        continue
                    actual_index = 0 if actual else 1
                if len(model) != len(market_odds) or not all(math.isfinite(p) and 0 <= p <= 1 for p in model + market_odds):
                    continue
                if any(abs(sum(probs) - 1) > 0.001 for probs in (model, market_odds)):
                    continue
                observations[market].append((model, market_odds, actual_index))
                if record.get("match_id") is not None:
                    matched_matches.add(int(record["match_id"]))
            except (TypeError, ValueError):
                continue
    rows = []
    for market, values in observations.items():
        if not values:
            continue
        model_brier = sum(_brier(model, actual) for model, _, actual in values) / len(values)
        odds_brier = sum(_brier(odds, actual) for _, odds, actual in values) / len(values)
        model_loss = sum(-math.log(max(1e-15, model[actual])) for model, _, actual in values) / len(values)
        odds_loss = sum(-math.log(max(1e-15, odds[actual])) for _, odds, actual in values) / len(values)
        rows.append({"Pazar": market, "Eşleşen örnek": len(values), "Model Brier": model_brier, "IdDaa Brier": odds_brier, "Brier farkı (model − IdDaa)": model_brier - odds_brier, "Model log-loss": model_loss, "IdDaa log-loss": odds_loss, "Log-loss farkı (model − IdDaa)": model_loss - odds_loss})
    return pd.DataFrame(rows), len(matched_matches)


@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def segmented_core_market_rows(records: list[dict[str, Any]]) -> dict[str, pd.DataFrame]:
    """Report core probability metrics grouped by league, season, and lead time."""
    group_fields = ("Lig", "Sezon", "Tahmin ufku")
    observations: dict[tuple[str, str, str], list[tuple[list[float], int]]] = {}
    for record in records:
        kickoff = pd.to_datetime(record.get("match_date"), utc=True, errors="coerce")
        predicted_at = pd.to_datetime(record.get("predicted_at"), utc=True, errors="coerce")
        if pd.isna(kickoff) or pd.isna(predicted_at) or predicted_at >= kickoff:
            horizon = "Bilinmiyor"
        else:
            lead_hours = (kickoff - predicted_at).total_seconds() / 3600
            horizon = (
                "0–1 saat" if lead_hours <= 1 else
                "1–6 saat" if lead_hours <= 6 else
                "6–24 saat" if lead_hours <= 24 else
                "24 saatten fazla"
            )
        groups = (
            str(record.get("league_name") or "Lig belirtilmemiş"),
            str(record.get("season") or "Sezon bilinmiyor"),
            horizon,
        )
        actual_result = str(record.get("actual_result") or "").casefold()
        actual_result = {"home": "home_win", "1": "home_win", "away": "away_win", "2": "away_win", "x": "draw"}.get(actual_result, actual_result)
        result_keys = ("home_win", "draw", "away_win")
        try:
            result_probs = [float(record.get(key)) for key in ("prob_home_win", "prob_draw", "prob_away_win")]
            actual_index = result_keys.index(actual_result)
            if all(math.isfinite(p) and 0 <= p <= 1 for p in result_probs):
                for field, group in zip(group_fields, groups):
                    observations.setdefault((field, group, "Maç sonucu (1X2)"), []).append((result_probs, actual_index))
        except (TypeError, ValueError):
            pass
        for prefix, label in (("over_2_5", "Toplam gol 2,5 üst"), ("btts", "Karşılıklı gol (KG Var)")):
            try:
                probability = float(record.get(f"prob_{prefix}"))
                actual = record.get(f"{prefix}_actual")
                if isinstance(actual, bool) and math.isfinite(probability) and 0 <= probability <= 1:
                    for field, group in zip(group_fields, groups):
                        observations.setdefault((field, group, label), []).append(([probability, 1 - probability], 0 if actual else 1))
            except (TypeError, ValueError):
                continue

    rows = {field: [] for field in group_fields}
    for (field, group, market), values in observations.items():
        calibration_pairs = [
            (max(probs), float(probs.index(max(probs)) == actual))
            for probs, actual in values
        ]
        rows[field].append({
            field: group,
            "Pazar": market,
            "Örnek": len(values),
            "Brier": sum(_brier(probs, actual) for probs, actual in values) / len(values),
            "Log-loss": sum(-math.log(max(1e-15, probs[actual])) for probs, actual in values) / len(values),
            "Kalibrasyon hatası": _expected_calibration_error(calibration_pairs),
        })
    return {
        field: pd.DataFrame(values).sort_values([field, "Pazar"], ignore_index=True)
        if values else pd.DataFrame()
        for field, values in rows.items()
    }


@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def market_performance_rows(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Summarize accuracy and probability quality for each evaluated market."""
    observations: dict[str, list[tuple[float, bool, float | None, float | None]]] = {}

    for record in records:
        result_probs = [record.get("prob_home_win"), record.get("prob_draw"), record.get("prob_away_win")]
        result_keys = ("home_win", "draw", "away_win")
        try:
            result_probs = [float(probability) for probability in result_probs]
        except (TypeError, ValueError):
            result_probs = []
        actual_result = str(record.get("actual_result") or "").casefold()
        result_aliases = {"home": "home_win", "1": "home_win", "away": "away_win", "2": "away_win", "x": "draw"}
        actual_result = result_aliases.get(actual_result, actual_result)
        if len(result_probs) == 3 and all(math.isfinite(p) and 0 <= p <= 1 for p in result_probs) and actual_result in result_keys:
            actual_index = result_keys.index(actual_result)
            confidence = max(result_probs)
            correct = result_keys[result_probs.index(confidence)] == actual_result
            brier = sum((p - float(index == actual_index)) ** 2 for index, p in enumerate(result_probs))
            loss = -math.log(max(1e-15, result_probs[actual_index]))
            observations.setdefault("Maç sonucu (1X2)", []).append((confidence, correct, brier, loss))

        for prefix, label in (("over_2_5", "Toplam gol 2,5 üst"), ("btts", "Karşılıklı gol (KG Var)")):
            p, actual, correct, stored_brier = (
                record.get(f"prob_{prefix}"), record.get(f"{prefix}_actual"),
                record.get(f"{prefix}_was_correct"), record.get(f"{prefix}_brier_score"),
            )
            try:
                p = float(p)
                brier = float(stored_brier) if stored_brier is not None else None
            except (TypeError, ValueError):
                continue
            if isinstance(actual, bool) and math.isfinite(p) and 0 <= p <= 1:
                if not isinstance(correct, bool):
                    correct = (p >= 0.5) == actual
                loss = -math.log(max(1e-15, p if actual else 1 - p))
                observations.setdefault(label, []).append((max(p, 1 - p), correct, brier if brier is not None else (p - float(actual)) ** 2, loss))

        performance = record.get("market_performance") or {}
        if not isinstance(performance, dict):
            continue
        total_goals = performance.get("total_goals") or {}
        if isinstance(total_goals, dict):
            by_line: dict[str, dict[str, dict[str, Any]]] = {}
            for key, value in total_goals.items():
                parts = key.split("_", 1)
                if len(parts) == 2 and parts[0] in {"over", "under"} and isinstance(value, dict):
                    by_line.setdefault(parts[1], {})[parts[0]] = value
            for line, sides in by_line.items():
                over, under = sides.get("over"), sides.get("under")
                try:
                    p_over = float(over["probability"]) if over else 1 - float(under["probability"])
                    actual_over = over.get("actual") if over else not under.get("actual")
                except (TypeError, ValueError, KeyError):
                    continue
                if line == "2_5" or not isinstance(actual_over, bool) or not math.isfinite(p_over) or not 0 <= p_over <= 1:
                    continue
                correct = (p_over >= 0.5) == actual_over
                p_actual = p_over if actual_over else 1 - p_over
                brier = (p_over - float(actual_over)) ** 2
                observations.setdefault(f"Toplam gol {line.replace('_', ',')} çizgisi", []).append((max(p_over, 1 - p_over), correct, brier, -math.log(max(1e-15, p_actual))))

        team_goals = performance.get("team_goals") or {}
        if isinstance(team_goals, dict):
            for key, value in team_goals.items():
                if not isinstance(value, dict):
                    continue
                parts = key.split("_over_", 1)
                if len(parts) != 2 or parts[0] not in {"home", "away"}:
                    continue
                try:
                    p = float(value["probability"])
                    actual = value["actual"]
                except (TypeError, ValueError, KeyError):
                    continue
                if not isinstance(actual, bool) or not math.isfinite(p) or not 0 <= p <= 1:
                    continue
                correct = (p >= 0.5) == actual
                label = "Ev sahibi" if parts[0] == "home" else "Deplasman"
                line = parts[1].replace("_", ",")
                observations.setdefault(f"{label} gol {line} üst", []).append((max(p, 1 - p), correct, (p - float(actual)) ** 2, -math.log(max(1e-15, p if actual else 1 - p))))

        double_chance = performance.get("double_chance") or {}
        if isinstance(double_chance, dict):
            choices = [value for value in double_chance.values() if isinstance(value, dict) and isinstance(value.get("actual"), bool)]
            try:
                choice = max(choices, key=lambda value: float(value["probability"]))
                p, actual = float(choice["probability"]), choice["actual"]
            except (ValueError, TypeError, KeyError):
                p = None
            if p is not None and 0 <= p <= 1:
                observations.setdefault("Çifte şans", []).append((p, actual, (p - float(actual)) ** 2, -math.log(max(1e-15, p if actual else 1 - p))))

        correct_score = performance.get("correct_score") or {}
        scores = (record.get("market_probabilities") or {}).get("correct_scores", [])
        if isinstance(correct_score, dict) and isinstance(correct_score.get("top_3_hit"), bool) and isinstance(scores, list):
            confidence = sum(float(score.get("probability", 0)) for score in scores if isinstance(score, dict))
            hit = correct_score["top_3_hit"]
            if math.isfinite(confidence) and 0 <= confidence <= 1:
                observations.setdefault("Doğru skor (ilk 3)", []).append((confidence, hit, (confidence - float(hit)) ** 2, -math.log(max(1e-15, confidence if hit else 1 - confidence))))

    rows = []
    for market, values in observations.items():
        if not values:
            continue
        count = len(values)
        hits = sum(hit for _, hit, _, _ in values)
        accuracy = hits / count
        z = 1.96
        denominator = 1 + z * z / count
        center = (accuracy + z * z / (2 * count)) / denominator
        half_width = z * math.sqrt(
            accuracy * (1 - accuracy) / count + z * z / (4 * count * count)
        ) / denominator
        pairs = [(confidence, float(hit)) for confidence, hit, _, _ in values]
        rows.append({
            "Pazar": market,
            "Örnek": count,
            "Doğru": hits,
            "Başarı %": 100 * accuracy,
            "%95 alt sınır": 100 * max(0.0, center - half_width),
            "%95 üst sınır": 100 * min(1.0, center + half_width),
            "Brier": sum(brier for _, _, brier, _ in values if brier is not None) / count,
            "Log-loss": sum(loss for _, _, _, loss in values if loss is not None) / count,
            "Sabit baz log-loss": math.log(3) if market == "Maç sonucu (1X2)" else math.log(2),
            "Kalibrasyon hatası": _expected_calibration_error(pairs),
        })
    return pd.DataFrame(rows).sort_values("Pazar").reset_index(drop=True) if rows else pd.DataFrame()

def latest_pre_match_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep one forecast per fixture after version and horizon filtering."""
    latest: dict[int, tuple[pd.Timestamp, dict[str, Any]]] = {}
    for row in records:
        predicted = pd.to_datetime(row.get("predicted_at"), utc=True, errors="coerce")
        kickoff = pd.to_datetime(row.get("match_date"), utc=True, errors="coerce")
        if row.get("match_id") is None or pd.isna(predicted) or pd.isna(kickoff) or predicted >= kickoff:
            continue
        match_id = int(row["match_id"])
        if match_id not in latest or predicted > latest[match_id][0]:
            latest[match_id] = (predicted, row)
    return [row for _, row in latest.values()]


def render_performance() -> None:
    source = st.radio(
        "Tahmin kaynağı", ["Güncel tahminler", "Eski model arşivi"], horizontal=True
    )
    if source == "Eski model arşivi":
        _render_archive_performance()
        return
    today = datetime.now(ISTANBUL).date()
    left, right = st.columns(2)
    start = left.date_input("Başlangıç", today - timedelta(days=29), format="DD.MM.YYYY", key="forecast_start")
    end = right.date_input("Bitiş", today, format="DD.MM.YYYY", key="forecast_end")
    if start > end:
        st.warning("Başlangıç tarihi bitiş tarihinden sonra olamaz.")
        return
    try:
        records = load_forecast_evaluation_results(start, end)
    except Exception as exc:
        st.error(f"Zaman damgalı tahminler yüklenemedi: {exc}")
        return
    if not records:
        st.info("Seçilen dönemde sonuçlanmış maçlara ait tahmin bulunamadı.")
        return
    versions = sorted({row["model_version"] for row in records}, reverse=True)
    leagues = sorted({row["league_name"] for row in records if row.get("league_name")})
    horizons = {"Son tahmin": None, "0–1 saat": "0_1h", "1–6 saat": "1_6h",
                "6–24 saat": "6_24h", "24 saatten fazla": "24h_plus"}
    model_col, league_col, horizon_col = st.columns(3)
    production = "Tüm üretim sürümleri"
    version = model_col.selectbox("Model sürümü", [production, *versions], key="forecast_version")
    league = league_col.selectbox("Lig", ["Tüm ligler", *leagues], key="forecast_league")
    horizon = horizons[horizon_col.selectbox("Tahmin ufku", list(horizons), key="forecast_horizon")]
    included_versions = {v for v in versions if "_shadow_" not in v} if version == production else {version}
    selected = latest_pre_match_records([
        row for row in records
        if row["model_version"] in included_versions
        and (league == "Tüm ligler" or row.get("league_name") == league)
        and (horizon is None or row["horizon_key"] == horizon)
    ])
    st.caption(
        "Her maç için seçilen aralıktaki son maç öncesi tahmin sayılır. "
        "Üretim sürümleri xG gölge modellerini içermez. Gölge modellerini ayrı seçebilirsiniz."
    )
    _render_metrics(selected, start, end, archived=False)


def _render_archive_performance() -> None:
    try:
        filter_options = load_evaluated_prediction_filter_options()
    except Exception as exc:
        st.error(f"Tahmin performansı filtreleri yüklenemedi: {exc}")
        return
    minimum = pd.to_datetime(filter_options.get("min_match_date"), utc=True, errors="coerce")
    maximum = pd.to_datetime(filter_options.get("max_match_date"), utc=True, errors="coerce")
    if pd.isna(minimum) or pd.isna(maximum):
        st.info("Henüz değerlendirilmiş tahmin bulunmuyor.")
        return
    minimum_day = minimum.tz_convert(ISTANBUL).date()
    maximum_day = maximum.tz_convert(ISTANBUL).date()
    versions = sorted(
        {str(version) for version in filter_options.get("model_versions", []) if version},
        reverse=True,
    )
    raw_leagues = filter_options.get("league_options") or []
    league_ids_by_name: dict[str, set[int]] = {}
    if isinstance(raw_leagues, list):
        for league in raw_leagues:
            if not isinstance(league, dict) or not league.get("name"):
                continue
            try:
                league_ids_by_name.setdefault(str(league["name"]), set()).add(
                    int(league["id"])
                )
            except (KeyError, TypeError, ValueError):
                continue
    league_options = sorted(league_ids_by_name)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        start_day = st.date_input(
            "Başlangıç",
            value=minimum_day,
            format="DD.MM.YYYY",
            key="performance_start",
        )
    with c2:
        end_day = st.date_input(
            "Bitiş",
            value=maximum_day,
            format="DD.MM.YYYY",
            key="performance_end",
        )
    with c3:
        version_filter = st.selectbox("Model sürümü", ["Tüm sürümler", *versions])
    with c4:
        league_filter = st.selectbox("Lig", ["Tüm ligler", *league_options])
    if start_day > end_day:
        st.warning("Başlangıç tarihi bitiş tarihinden sonra olamaz.")
        return
    selected_league_ids = (
        tuple(sorted(league_ids_by_name[league_filter]))
        if league_filter != "Tüm ligler"
        else None
    )
    try:
        selected = load_evaluated_prediction_results(
            start_day,
            end_day,
            model_version=(
                version_filter if version_filter != "Tüm sürümler" else None
            ),
            league_ids=selected_league_ids,
        )
    except Exception as exc:
        st.error(f"Tahmin performansı yüklenemedi: {exc}")
        return
    _render_metrics(selected, start_day, end_day, archived=True)


def _render_metrics(
    selected: list[dict[str, Any]], start_day: date, end_day: date, *, archived: bool
) -> None:
    if not selected:
        st.info("Seçilen dönemde ölçülebilir pazar tahmini bulunamadı.")
        return
    table = market_performance_rows(selected)
    if table.empty:
        st.info("Seçilen dönemde ölçülebilir pazar tahmini bulunamadı.")
        return
    total = int(table["Örnek"].sum())
    correct = int(table["Doğru"].sum())
    a, b, c = st.columns(3)
    a.metric("Değerlendirilen maç", f"{len(selected):,}")
    b.metric("Tüm pazar kararları", f"{correct:,} / {total:,} · %{100 * correct / total:.1f}")
    c.metric("Pazar sayısı", f"{len(table)}")
    st.caption(
        f"Dönem: {start_day:%d.%m.%Y}–{end_day:%d.%m.%Y}. Her pazarın örnek sayısı farklıdır; "
        "toplu oran karar başına eşit ağırlıklıdır ve bahis getirisi değildir. "
        "Başarı oranının %95 aralığı Wilson güven aralığıdır; küçük örneklemde belirsizlik artar. "
        "Sabit baz log-loss, 1X2 için üç eşit olasılık, ikili marketler için %50 olasılık kullanır. "
        "Bu ölçümlerden yatırım getirisi hesaplanamaz."
    )
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Başarı %": st.column_config.NumberColumn(format="%.1f%%"),
            "%95 alt sınır": st.column_config.NumberColumn(format="%.1f%%"),
            "%95 üst sınır": st.column_config.NumberColumn(format="%.1f%%"),
            "Brier": st.column_config.NumberColumn(format="%.3f"),
            "Log-loss": st.column_config.NumberColumn(format="%.3f"),
            "Sabit baz log-loss": st.column_config.NumberColumn(format="%.3f"),
            "Kalibrasyon hatası": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.caption("Brier, log-loss ve 10 dilimli kalibrasyon hatasında düşük değer daha iyidir. Kalibrasyon, seçilen sonucun güven olasılığını gerçekleşen isabetle karşılaştırır.")
    st.markdown("#### Lig, sezon ve tahmin ufkuna göre olasılık kalitesi")
    segmented = segmented_core_market_rows(selected)
    league_tab, season_tab, horizon_tab = st.tabs(["Lig", "Sezon", "Tahmin ufku"])
    for tab, key in ((league_tab, "Lig"), (season_tab, "Sezon"), (horizon_tab, "Tahmin ufku")):
        with tab:
            segment_table = segmented[key]
            if segment_table.empty:
                st.info("Bu kırılım için ölçülebilir değerlendirme bulunamadı.")
            else:
                st.dataframe(
                    segment_table,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Brier": st.column_config.NumberColumn(format="%.3f"),
                        "Log-loss": st.column_config.NumberColumn(format="%.3f"),
                        "Kalibrasyon hatası": st.column_config.NumberColumn(format="%.3f"),
                    },
                )
    st.caption("Tahmin ufku, tahminin kaydedildiği an ile maç başlangıcı arasındaki süredir. ‘Sezon bilinmiyor’ satırları sezon alanı eski maç kayıtlarında bulunmadığı için oluşabilir; bu kayıtlar takvim yılına göre tahmin edilmez.")
    st.markdown("#### Model ile tahmin anındaki IdDaa piyasası")
    if archived:
        st.caption("Tarihsel oranlar bu karşılaştırma istendiğinde yüklenir.")
        if st.button("Tahmin öncesi oran karşılaştırmasını yükle", key="load_performance_market_comparison"):
            st.session_state["performance_market_comparison_requested"] = True
        if not st.session_state.get("performance_market_comparison_requested"):
            return
        comparison_records, history_available = load_iddaa_market_history(selected)
        if not history_available:
            st.info("Tarihsel oran kayıtlarına şu an erişilemiyor.")
            return
    else:
        keys = tuple(
            (int(row["match_id"]), row["odds_captured_at"])
            for row in selected if row.get("odds_captured_at")
        )
        try:
            prices = load_snapshot_prices(keys)
        except Exception:
            st.info("Tahmin anındaki oranlar doğrulanamadı. Karşılaştırma şu an kullanılamıyor.")
            return
        comparison_records = [
            row | {"iddaa_market_probs": prices.get((int(row["match_id"]), row.get("odds_captured_at")), {})}
            for row in selected
        ]
        st.caption("Yalnızca tahmindeki maç ve oran kayıt zamanı ile birebir eşleşen pazarlar gösterilir.")
    comparison, covered_matches = model_vs_iddaa_rows(comparison_records)
    st.caption(
        f"Aynı maç ve pazarlar karşılaştırılır; yalnızca tahmin zamanında veya öncesinde yakalanmış IdDaa oranları kullanılır. "
        f"Oran kapsamı: {covered_matches}/{len({int(row['match_id']) for row in selected if row.get('match_id') is not None})} maç. "
        "Oranların marjı her markette normalize edilmiştir. Fark sütunlarında negatif değer model lehinedir; bu ölçüler bahis getirisi değildir."
    )
    if comparison.empty:
        st.info("Seçili maçlarda tahmin zamanından önce yakalanmış, karşılaştırılabilir IdDaa oranı bulunamadı.")
    else:
        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True,
            column_config={
                "Model Brier": st.column_config.NumberColumn(format="%.3f"),
                "IdDaa Brier": st.column_config.NumberColumn(format="%.3f"),
                "Brier farkı (model − IdDaa)": st.column_config.NumberColumn(format="%.3f"),
                "Model log-loss": st.column_config.NumberColumn(format="%.3f"),
                "IdDaa log-loss": st.column_config.NumberColumn(format="%.3f"),
                "Log-loss farkı (model − IdDaa)": st.column_config.NumberColumn(format="%.3f"),
            },
        )
