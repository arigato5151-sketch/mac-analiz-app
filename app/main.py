"""Streamlit match center and completed-match statistics archive."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.odds_quality import total_market_key
from app.auth import render_auth_sidebar
from app.archive_data import count_completed_match_history, load_completed_match_history
from app.archive import render_archive
from app.forecast import (
    cup_strength_warning,
    market_probability_tables,
    model_corner_forecast,
    model_half_forecast,
    model_match_forecast,
    summarize_team_form,
    team_recent_matches,
)
from app.performance import (
    load_evaluated_prediction_filter_options,
    load_evaluated_prediction_results,
    load_forecast_evaluation_results,
    load_iddaa_market_history,
    load_snapshot_prices,
    render_performance,
)
from app.localization import COUNTRY_NAMES_TR, LEAGUE_NAMES_TR
from app.market_mapping import full_time_market, is_compound_selection, standard_market_price, total_goals_outcome
from app.ai_match_analysis import (
    AUTO_COMPLETION_REASON,
    NVIDIA_MIN_PROBABILITY,
    MatchAnalysisAIError,
    check_nvidia_coupons,
    coupon_capacity,
    coupon_market_key,
    coupon_price_eligible,
    coupon_reason,
    confirmed_lineup_context,
    generate_ai_coupon_variants,
    iddaa_odds_revision,
    _model_markets,
    previous_lineup_context,
    previous_match_ids_for_fixture,
)
from app.coupon_evidence import coupon_evidence
from app.coupon_results import (
    coupon_market_family,
    coupon_selection_odds,
    coupon_total_odds,
    describe_coupon_market,
)
from config.nvidia import NVIDIA_MODEL, nvidia_provider
from config.settings import get_optional_setting
from app.components.data import (
    get_db,
    is_coupon_generator_authorized,
    load_league_match_history,
    load_match_statistics_check_times,
    load_match_day,
    load_iddaa_market_labels,
    load_ai_coupon_learning_summary,
    load_ai_coupon_history,
    load_recent_coupon_reasons,
    load_ai_coupon_market_keys,
    load_ai_coupon_runs,
    load_recent_team_matches,
    load_fixture_lineups_for_matches,
    load_previous_team_match_history,
    load_reference_catalog,
    submit_ai_analysis_feedback,
    submit_ai_coupon_runs,
)

ISTANBUL = ZoneInfo("Europe/Istanbul")
# Bump this when forecast logic or the persisted analysis JSON contract changes.
ANALYSIS_MODEL_VERSION = "form_poisson_ai_v22"
XG_SHADOW_MODEL_VERSION = f"{ANALYSIS_MODEL_VERSION}_xg_shadow_v1"
NON_PLAYABLE_MATCH_STATUSES = {"postponed", "cancelled", "unlisted"}

if __name__ == "__main__":
    st.set_page_config(page_title="Maç Merkezi", page_icon="⚽", layout="wide")
    st.markdown(
        """
        <style>
        .block-container{max-width:1440px;padding-top:1.6rem;padding-bottom:3rem}
        .hero{padding:1.5rem 1.8rem;border:1px solid rgba(140,160,190,.18);border-radius:20px;
          background:linear-gradient(120deg,#101c31 0%,#152b3c 55%,#153a36 100%);margin-bottom:1.2rem}
        .hero-kicker{color:#84e0be;text-transform:uppercase;letter-spacing:.12em;font-size:.78rem;font-weight:700}
        .hero h1{margin:.4rem 0 .2rem;font-size:2.2rem}.hero p{color:#c1cedb;margin:0}
        .match-title{font-size:1.25rem;font-weight:700;margin:.2rem 0 .7rem}
        .market-head{font-size:1rem;font-weight:700;margin:.4rem 0 .2rem}
        [data-testid="stMetric"]{background:rgba(128,150,180,.08);padding:.8rem 1rem;border-radius:14px}
        </style>
        """,
        unsafe_allow_html=True,
    )


def unpack_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}




def market_rows(payload: dict[str, Any], labels: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for market in payload.get("markets", []):
        selections = []
        for selection in market.get("selections", []):
            try:
                odd = standard_market_price(selection)
            except (TypeError, ValueError):
                continue
            if odd > 1:
                selections.append((str(selection.get("name") or selection.get("id") or "Seçim"), odd))
        if len(selections) < 2:
            continue
        implied = [1 / odd for _, odd in selections]
        total = sum(implied)
        line = market.get("line")
        market_code = market.get("market_id")
        sport_type = market.get("sport_type")
        market_key = f"{sport_type if sport_type is not None else ''}:{market_code if market_code is not None else ''}"
        configured_name = (
            labels.get(market_key)
            or labels.get(str(market_code if market_code is not None else ""))
        )
        # The event feed stores a generic market_name for team-goal codes.
        # Preserve the code meaning across the sport-type variants in stored quotes.
        if str(sport_type) in {"2", "4"}:
            team_goal_name = (
                {(2, 603): "Ev Sahibi Gol Alt/Üst", (2, 604): "Deplasman Gol Alt/Üst",
                 (4, 203): "Ev Sahibi Gol Alt/Üst", (4, 207): "Deplasman Gol Alt/Üst"}
                .get((int(sport_type), int(market_code))) if market_code is not None else None
            )
            if team_goal_name and str(configured_name or "").casefold() in {"", "maç sonucu alt/üst", "mac sonucu alt/ust"}:
                configured_name = team_goal_name
        name = str(
            configured_name
            or market.get("market_name")
            or _infer_legacy_market_name(selections)
            or (f"Market {market_code}" if market_code is not None else "Diğer market")
        )
        if line not in (None, "", 0, "0"):
            name = f"{name} · {line}"
        rows.append({
            "name": name,
            "source_name": str(configured_name or market.get("market_name") or name),
            "line": line,
            "market_id": market_code,
            "sport_type": sport_type,
            "selections": [
                {"name": item[0], "odds": item[1], "probability": prob / total}
                for item, prob in zip(selections, implied)
            ],
            "overround": total - 1,
        })
    return rows


def all_market_quote_rows(
    payload: dict[str, Any],
    labels: dict[str, str],
    inconsistent_keys: set[tuple[str, str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Build a complete IdDaa odds table, including markets outside model coverage."""
    rows: list[dict[str, Any]] = []
    for market in payload.get("markets", []):
        code = market.get("market_id")
        sport_type = market.get("sport_type")
        key = f"{sport_type if sport_type is not None else ''}:{code if code is not None else ''}"
        name = str(labels.get(key) or labels.get(str(code or "")) or market.get("market_name") or f"Market {code or ''}")
        if market.get("line") not in (None, "", 0, "0"):
            name = f"{name} · {market['line']}"
        selections = []
        for selection in market.get("selections", []):
            try:
                odd = standard_market_price(selection)
            except (TypeError, ValueError):
                continue
            if odd > 1:
                selections.append((str(selection.get("name") or selection.get("id") or "Seçim"), odd))
        implied = [1 / odd for _, odd in selections]
        total = sum(implied)
        for (selection_name, odd), probability in zip(selections, implied):
            row = {
                "Market": name,
                "Seçim": selection_name,
                "Oran": f"{odd:.2f}",
                "Piyasa %": f"%{probability / total * 100:.1f}" if len(selections) > 1 and total else "—",
            }
            if total_market_key(market) in (inconsistent_keys or set()):
                row["Veri kontrolü"] = "Çizgilerle tutarsız; doğrulanana kadar kullanmayın"
            rows.append(row)
    return rows


def _infer_legacy_market_name(selections: list[tuple[str, float]]) -> str | None:
    """Give old code-less market rows a useful label from their outcomes."""
    names = [name.strip().casefold() for name, _ in selections]
    normalized = {" ".join(name.replace("-", " ").split()) for name in names}
    if normalized.issubset({"1", "x", "2"}) and len(normalized) >= 2:
        return "Maç Sonucu"
    if normalized.issubset({"ev sahibi", "beraberlik", "deplasman"}) and len(normalized) >= 2:
        return "Maç Sonucu"
    if any("üst" in name or "alt" in name or "over" in name or "under" in name for name in names):
        return "Alt/Üst"
    if any("karşılıklı" in name or "both teams" in name or name in {"kg var", "kg yok"} for name in names):
        return "Karşılıklı Gol"
    if normalized.issubset({"evet", "hayır", "yes", "no"}):
        return "Evet / Hayır"
    return None


























def quote_selection_model_probability(
    market: dict[str, Any], selection_name: str, forecast: dict[str, Any] | None,
    corners: dict[str, Any] | None,
) -> float | None:
    """Match a quoted selection to an outcome computed by the statistical model."""
    if forecast is None:
        return None
    label = selection_name.casefold().strip().replace("ı", "i").replace("ş", "s").replace("ü", "u").replace("ö", "o").replace("ç", "c").replace("ğ", "g")
    if label == "0":
        label = "x"
    if label.replace(" ", "") in {"1ve0", "0ve1"}:
        label = "1x"
    elif label.replace(" ", "") in {"0ve2", "2ve0"}:
        label = "x2"
    elif label.replace(" ", "") in {"1ve2", "2ve1"}:
        label = "12"
    market_name = str(market.get("source_name") or market.get("name") or "").casefold()
    market_name = market_name.replace("ı", "i").replace("ş", "s").replace("ü", "u").replace("ö", "o").replace("ç", "c").replace("ğ", "g")
    market_context = f"{market_name} {label}"
    if any(word in market_name or word in label for word in ("kart", "card", "sari", "kirmizi", "yari", "half time", "ilk yari")):
        return None
    if any(word in market_context for word in ("korner", "corner")):
        matrix = corners["score_matrix"] if corners else None
    else:
        matrix = forecast["score_matrix"]
    if matrix is None:
        return None

    line_value = market.get("line")
    if line_value in (None, "", 0, "0"):
        match = re.search(r"\d+(?:[.,]\d+)?", str(market.get("name") or ""))
        line_value = match.group(0) if match else None
    try:
        line = float(str(line_value).replace(",", ".")) if line_value is not None else None
    except (TypeError, ValueError):
        line = None

    if any(word in market_name for word in ("karsilikli", "both teams", "kg")):
        probability = forecast["btts"]
        return probability if any(word in label for word in ("var", "evet", "yes")) else 1 - probability if any(word in label for word in ("yok", "hayir", "no")) else None
    if full_time_market(market) == "double_chance" and label.replace(" ", "") in {"1x", "x2", "12"}:
        code = label.replace(" ", "")
        return {"1x": forecast["home_win"] + forecast["draw"], "x2": forecast["draw"] + forecast["away_win"], "12": forecast["home_win"] + forecast["away_win"]}.get(code)
    outcomes = {
        ("x" if str(item.get("name", "")).casefold().strip() == "0" else str(item.get("name", "")).casefold().strip().replace("ı", "i").replace("ş", "s").replace("ü", "u").replace("ö", "o").replace("ç", "c").replace("ğ", "g"))
        for item in market.get("selections", [])
    }
    if full_time_market(market) == "result" and outcomes == {"1", "x", "2"} and label in outcomes:
        return {"1": forecast["home_win"], "x": forecast["draw"], "2": forecast["away_win"]}[label]

    selection_line = re.search(r"(\d+)\s*[-–:]\s*(\d+)", label)
    if selection_line:
        home_score, away_score = map(int, selection_line.groups())
        return matrix[home_score][away_score] if home_score < len(matrix) and away_score < len(matrix[home_score]) else 0.0

    is_over = any(word in label for word in ("ust", "over"))
    is_under = any(word in label for word in ("alt", "under"))
    if line is not None and (is_over or is_under):
        is_corner_market = any(word in market_name for word in ("korner", "corner"))
        team_side = "home" if any(word in market_context for word in ("ev sahibi", "home team", "ev gol", "ev korner", "home corner")) else "away" if any(word in market_context for word in ("deplasman", "away team", "dep gol", "dep korner", "away corner")) else None
        has_goal_context = any(word in market_context for word in ("gol", "goal", "alt/ust", "over/under", "toplam", "takim", "team"))
        if not is_corner_market and team_side is None and not has_goal_context:
            return None
        over = sum(
            matrix[h][a]
            for h in range(len(matrix)) for a in range(len(matrix[h]))
            if (h if team_side == "home" else a if team_side == "away" else h + a) > line
        )
        probability = over if is_over else 1 - over
        return probability
    if line is None and (label in {"evet", "hayir", "yes", "no"}):
        return None
    return None


def render_model_forecast(
    row: dict[str, Any],
    history: pd.DataFrame,
    markets: list[dict[str, Any]],
    *,
    precomputed: dict[str, Any] | None = None,
    show_details: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    forecast = (
        precomputed.get("forecast")
        if precomputed is not None
        else model_match_forecast(row, history)
    )
    if forecast is None:
        st.info("Bu ligde model tahmini üretmek için yeterli maç geçmişi yok.")
        return None, None
    warning = cup_strength_warning(
        row.get("league_id"), forecast.get("home_sample"), forecast.get("away_sample")
    )
    if warning:
        st.warning(warning)
    corners = (
        precomputed.get("corners")
        if precomputed is not None
        else model_corner_forecast(row, history)
    )
    if not show_details:
        return forecast, corners
    # Index quoted selections by market category and line for inline display
    # within the corresponding model tables below.
    quote_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    half_quote_index: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    for market in markets:
        for selection in market["selections"]:
            probability = quote_selection_model_probability(
                market, selection["name"], forecast, corners
            )
            market_name = str(market.get("source_name") or market.get("name") or "").casefold()
            label = selection["name"].casefold().strip()
            for source, target in (("ı", "i"), ("ş", "s"), ("ü", "u"), ("ö", "o"), ("ç", "c"), ("ğ", "g")):
                market_name = market_name.replace(source, target)
                label = label.replace(source, target)
            compact_label = label.replace(" ", "")
            label = {"0": "x", "1ve0": "1x", "0ve1": "1x", "0ve2": "x2", "2ve0": "x2", "1ve2": "12", "2ve1": "12"}.get(compact_label, label)
            if is_compound_selection(label):
                # A combined outcome such as "Üst ve Yok" is not the pure
                # "Üst" selection and must never overwrite its quote.
                continue
            line_value = market.get("line")
            if line_value in (None, "", 0, "0"):
                match = re.search(r"\d+(?:[.,]\d+)?", f"{market.get('name') or ''} {label}")
                line_value = match.group(0) if match else ""
            line_key = str(line_value).replace(",", ".")
            market_context = f"{market_name} {label}"
            sport_type = str(market.get("sport_type") or "")
            market_id = str(market.get("market_id") or "")
            second_half = any(term in market_context for term in ("2. yari", "2 yari", "ikinci yari", "second half")) or (sport_type == "4" and market_id == "321")
            first_half = any(term in market_context for term in ("1. yari", "1 yari", "ilk yari", "first half", "yari"))
            half_number = 2 if second_half else 1 if first_half or (sport_type == "2" and market_id in {"36", "60", "722", "723"}) else None
            half_category = (
                "result" if market_id in {"36", "321"} or (half_number == 2 and "sonuc" in market_context)
                else "total" if market_id == "60" or (half_number == 2 and any(term in market_context for term in ("alt/ust", "over/under", "toplam")))
                else "home_goals" if market_id == "722"
                else "away_goals" if market_id == "723"
                else None
            )
            if half_number and half_category:
                if half_category == "result":
                    half_outcome = (
                        "1" if label in {"1", "1.", "ev sahibi", "ev sahibi kazanir", "home"}
                        else "x" if label in {"0", "x", "eşit", "esit", "beraberlik", "draw"}
                        else "2" if label in {"2", "2.", "deplasman", "deplasman kazanir", "away"}
                        else label
                    )
                    line_key = ""
                else:
                    half_outcome = "x" if label == "0" else label
                if half_category != "result" and label in {"ust", "over"}:
                    half_outcome = "over"
                elif half_category != "result" and label in {"alt", "under"}:
                    half_outcome = "under"
                half_quote_index[(half_number, half_category, line_key, half_outcome)] = {
                    "odds": selection["odds"],
                    "market_probability": selection["probability"],
                    "market": market["name"],
                }
                continue
            if (sport_type, market_id) in {("4", "203"), ("2", "603")}:
                category = "home_goals"
            elif (sport_type, market_id) in {("4", "207"), ("2", "604")}:
                category = "away_goals"
            elif any(term in market_context for term in ("korner", "corner")):
                category = "home_corners" if any(term in market_context for term in ("ev sahibi", "ev korner", "home team", "home corner")) else "away_corners" if any(term in market_context for term in ("deplasman", "dep korner", "away team", "away corner")) else "corners"
            elif any(term in market_context for term in ("ev sahibi", "home team", "ev gol")):
                category = "home_goals"
            elif any(term in market_context for term in ("deplasman", "away team", "dep gol")):
                category = "away_goals"
            elif any(term in market_context for term in ("karsilikli", "both teams", "kg")):
                category = "btts"
            elif re.search(r"\d+\s*[-–:]\s*\d+", label):
                category, line_key = "score", ""
                outcome = re.sub(r"\s*[-–:]\s*", "-", label)
                quote_index[(category, line_key, outcome)] = {
                    "odds": selection["odds"],
                    "market_probability": selection["probability"],
                    "model_probability": probability,
                    "market": market["name"],
                }
                continue
            elif full_time_market(market) == "double_chance" and label in {"1x", "x2", "12"}:
                category, line_key = "double_chance", label.replace(" ", "")
            elif label in {"1", "x", "2"} and full_time_market(market) == "result":
                category, line_key = "result", label
            elif (
                any(term in market_context for term in ("gol", "goal", "alt/ust", "over/under", "toplam"))
                and total_goals_outcome(label) is not None
            ):
                category = "total_goals"
            else:
                continue
            outcome = (
                total_goals_outcome(label)
                or ("yes" if label in {"var", "evet", "yes"}
                else "no" if label in {"yok", "hayir", "no"}
                else label)
            )
            quote_index[(category, line_key, outcome)] = {
                "odds": selection["odds"],
                "market_probability": selection["probability"],
                "model_probability": probability,
                "market": market["name"],
            }

    def quote_columns(category: str, line: float | str, outcome: str) -> dict[str, str]:
        quote = quote_index.get((category, str(line), outcome))
        if not quote:
            return {"Oran": "—", "Piyasa %": "—"}
        return {
            "Oran": f"{quote['odds']:.2f}",
            "Piyasa %": f"%{quote['market_probability'] * 100:.1f}",
        }

    total_table, team_table, outcome_table = market_probability_tables(forecast)
    with st.expander("🤖 Tüm maç tahminleri ve karşılık gelen oranlar", expanded=True):
        st.markdown("#### Model tahmini · Form Poisson")
        st.metric("En olası skor", forecast["most_likely_score"])
        if forecast["tuning_matches"] and forecast["tuning_log_loss"] is not None:
            tuning_note = (
                f"Form ağırlığı {forecast['tuning_selection_matches']} eski maçta seçildi; "
                f"sonraki {forecast['tuning_matches']} maçta 1X2 log-loss "
                f"{forecast['tuning_log_loss']:.3f} (sabit ağırlık: "
                f"{forecast['tuning_baseline_log_loss']:.3f}; düşük değer daha iyi). "
                f"Uygulanan önsel: {forecast['recent_form_prior']:g}. "
            )
        else:
            tuning_note = "Ayrı değerlendirme için yeterli geçmiş maç bulunmadığından varsayılan form ağırlığı kullanılıyor. "
            st.info(
                "Form ağırlığı doğrulaması ve geçmiş performans metrikleri için yetersiz veri var. "
                "En az 30 maçlık bağımsız değerlendirme örneği gerektiğinden metrikler gösterilmiyor."
            )
        st.caption(
            f"Bağımsız Poisson modeli · lig ortalaması ve takımların aynı ligdeki son maçları. "
            f"Lig örneklemi: {forecast['history_count']} maç; takım örneklemi: "
            f"{forecast['home_sample']} / {forecast['away_sample']} maç. "
            f"Beklenen gol: {forecast['expected_home']:.2f}–{forecast['expected_away']:.2f}. "
            f"{tuning_note}"
            "Model maç oranlarından türetilmez ve gol sayılarını bağımsız Poisson değişkenleri varsayar. "
            "Kadro, sakatlık, kart ve maç içi olaylar bu hesaplamaya dahil değildir; olasılıklar istatistiksel tahmindir."
        )
        if forecast["tuning_market_metrics"]:
            market_labels = {
                "result": "Maç sonucu (1X2)",
                "over_2_5": "Toplam gol 2.5 üst",
                "btts": "Karşılıklı gol var",
            }
            evaluation_rows = []
            for market, metrics in forecast["tuning_market_metrics"].items():
                evaluation_rows.append({
                    "Market": market_labels[market],
                    "Örnek": metrics["sample_size"],
                    "Durum": (
                        "Yetersiz veri"
                        if metrics["status"] == "insufficient_data"
                        else "Değerlendirildi"
                    ),
                    "Model log-loss": metrics["model_log_loss"],
                    "Sabit log-loss": metrics["baseline_log_loss"],
                    "Model Brier": metrics["model_brier_score"],
                    "Sabit Brier": metrics["baseline_brier_score"],
                    "Model kalibrasyon": metrics["model_calibration_error"],
                    "Sabit kalibrasyon": metrics["baseline_calibration_error"],
                })
            with st.expander("Geçmiş maçlarda zaman sıralı model değerlendirmesi"):
                st.caption(
                    "Ağırlıklar erken dönemden seçildi; aşağıdaki log-loss daha sonraki, "
                    "seçimde kullanılmayan maçlarda hesaplandı. Brier ve 10 dilimli kalibrasyon "
                    "hatası da gösterilir (düşük değer daha iyi). Lig bazlıdır; küçük örneklem "
                    "tek başına modelin gelecekte daha başarılı olacağını göstermez."
                )
                st.dataframe(
                    pd.DataFrame(evaluation_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Model log-loss": st.column_config.NumberColumn(format="%.3f"),
                        "Sabit log-loss": st.column_config.NumberColumn(format="%.3f"),
                        "Model Brier": st.column_config.NumberColumn(format="%.3f"),
                        "Sabit Brier": st.column_config.NumberColumn(format="%.3f"),
                        "Model kalibrasyon": st.column_config.NumberColumn(format="%.3f"),
                        "Sabit kalibrasyon": st.column_config.NumberColumn(format="%.3f"),
                    },
                )
        st.markdown("#### Tahminler ve karşılık gelen oranlar")
        st.markdown("**Tüm tahminler**")
        total_rows = []
        for line in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5):
            over = sum(forecast["score_matrix"][h][a] for h in range(len(forecast["score_matrix"])) for a in range(len(forecast["score_matrix"][h])) if h + a > line)
            for outcome, probability in (("over", over), ("under", 1 - over)):
                total_rows.append({"Pazar": f"Toplam Gol Alt/Üst · {line}", "Seçim": "Üst" if outcome == "over" else "Alt", "Model tahmini": probability, **quote_columns("total_goals", line, outcome)})
        for key, label in (("1", "1 · Ev sahibi"), ("x", "X · Beraberlik"), ("2", "2 · Deplasman")):
            probability = {"1": forecast["home_win"], "x": forecast["draw"], "2": forecast["away_win"]}[key]
            total_rows.append({"Pazar": "Maç Sonucu", "Seçim": label, "Model tahmini": probability, **quote_columns("result", key, key)})
        for key, probability in (("1x", forecast["home_win"] + forecast["draw"]), ("x2", forecast["draw"] + forecast["away_win"]), ("12", forecast["home_win"] + forecast["away_win"])):
            total_rows.append({"Pazar": "Çifte Şans", "Seçim": key.upper(), "Model tahmini": probability, **quote_columns("double_chance", key, key)})
        for outcome, probability in (("yes", forecast["btts"]), ("no", 1 - forecast["btts"])):
            total_rows.append({"Pazar": "Karşılıklı Gol", "Seçim": "Var" if outcome == "yes" else "Yok", "Model tahmini": probability, **quote_columns("btts", "", outcome)})
        def render_half_table(half: int, half_label: str) -> None:
            half_forecast = (
                precomputed.get("halves", {}).get(str(half))
                if precomputed is not None
                else model_half_forecast(row, history, half=half)
            )
            if half_forecast is None:
                st.caption(f"{half_label}: en az 20 geçmiş devre skoru olmadığı için tahmin üretilemedi.")
                return
            st.caption(
                f"Yarıya özel Poisson modeli · {half_forecast['history_count']} lig maçı; "
                f"beklenen gol {half_forecast['expected_home']:.2f}–{half_forecast['expected_away']:.2f}."
            )
            def add_row(category: str, line: str, outcome: str, label: str, probability: float) -> None:
                quote = half_quote_index.get((half, category, line, outcome))
                total_rows.append({
                    "Pazar": f"{half_label} · {label}",
                    "Seçim": "Üst" if outcome == "over" else "Alt" if outcome == "under" else {"1": "1 · Ev sahibi", "x": "X · Beraberlik", "2": "2 · Deplasman"}.get(outcome, outcome),
                    "Model tahmini": probability,
                    "Oran": f"{quote['odds']:.2f}" if quote else "—",
                    "Piyasa %": f"%{quote['market_probability'] * 100:.1f}" if quote else "—",
                })

            matrix = half_forecast["score_matrix"]
            for key, label, probability in (
                ("1", "Yarı sonucu", half_forecast["home_win"]),
                ("x", "Yarı sonucu", half_forecast["draw"]),
                ("2", "Yarı sonucu", half_forecast["away_win"]),
            ):
                add_row("result", "", key, label, probability)
            for line in (0.5, 1.5, 2.5):
                over = sum(matrix[h][a] for h in range(len(matrix)) for a in range(len(matrix[h])) if h + a > line)
                for outcome, probability in (("over", over), ("under", 1 - over)):
                    add_row("total", str(line), outcome, f"Yarı toplam gol · {line}", probability)
            for line in (0.5, 1.5):
                for side, category, prefix in (("home", "home_goals", "Ev"), ("away", "away_goals", "Dep")):
                    over = sum(matrix[h][a] for h in range(len(matrix)) for a in range(len(matrix[h])) if (h if side == "home" else a) > line)
                    for outcome, probability in (("over", over), ("under", 1 - over)):
                        add_row(category, str(line), outcome, f"Takım golü · {line} · {prefix}", probability)

        render_half_table(1, "1. Yarı")
        render_half_table(2, "2. Yarı")

        matrix = forecast["score_matrix"]
        for line in (0.5, 1.5, 2.5, 3.5):
            for side, prefix in (("home", "Ev"), ("away", "Dep")):
                over = sum(matrix[h][a] for h in range(len(matrix)) for a in range(len(matrix[h])) if (h if side == "home" else a) > line)
                category = "home_goals" if side == "home" else "away_goals"
                for outcome, probability in (("over", over), ("under", 1 - over)):
                    total_rows.append({"Pazar": f"Takım golü · {line} · {prefix}", "Seçim": "Üst" if outcome == "over" else "Alt", "Model tahmini": probability, **quote_columns(category, line, outcome)})

        if corners is None:
            st.caption("Korner tahmini için bu ligde yeterli tamamlanmış korner istatistiği bulunmuyor.")
            for (category, line, outcome), quote in quote_index.items():
                if category not in {"corners", "home_corners", "away_corners"}:
                    continue
                total_rows.append({
                    "Pazar": f"{quote['market']} · {line}",
                    "Seçim": "Üst" if outcome == "over" else "Alt" if outcome == "under" else outcome,
                    "Model tahmini": None, "Oran": f"{quote['odds']:.2f}",
                    "Piyasa %": f"%{quote['market_probability'] * 100:.1f}",
                })
        else:
            for line in (6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5):
                over = sum(corners["score_matrix"][h][a] for h in range(len(corners["score_matrix"])) for a in range(len(corners["score_matrix"][h])) if h + a > line)
                for outcome, probability in (("over", over), ("under", 1 - over)):
                    total_rows.append({"Pazar": f"Toplam korner · {line}", "Seçim": "Üst" if outcome == "over" else "Alt", "Model tahmini": probability, **quote_columns("corners", line, outcome)})
            for line in (2.5, 3.5, 4.5, 5.5, 6.5):
                for side, prefix in (("home", "Ev"), ("away", "Dep")):
                    over = sum(corners["score_matrix"][h][a] for h in range(len(corners["score_matrix"])) for a in range(len(corners["score_matrix"][h])) if (h if side == "home" else a) > line)
                    for outcome, probability in (("over", over), ("under", 1 - over)):
                        total_rows.append({"Pazar": f"Takım korneri · {line} · {prefix}", "Seçim": "Üst" if outcome == "over" else "Alt", "Model tahmini": probability, **quote_columns(f"{side}_corners", line, outcome)})
            st.caption(f"Korner Poisson modeli · {corners['history_count']} lig maçı; beklenen korner: {corners['home_expected']:.2f}–{corners['away_expected']:.2f}.")

        matrix = forecast["score_matrix"]
        scores = sorted(((matrix[h][a], h, a) for h in range(len(matrix)) for a in range(len(matrix[h]))), reverse=True)[:5]
        for probability, home, away in scores:
            score_key = f"{home}-{away}"
            score_quote = quote_index.get(("score", "", score_key), {})
            total_rows.append({"Pazar": "Doğru skor", "Seçim": score_key.replace("-", "–"), "Model tahmini": probability, "Oran": f"{score_quote['odds']:.2f}" if score_quote else "—", "Piyasa %": f"%{score_quote['market_probability'] * 100:.1f}" if score_quote else "—"})

        st.dataframe(
            pd.DataFrame(total_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Model tahmini": st.column_config.NumberColumn(
                    "Model tahmini",
                    format="percent",
                )
            },
        )

        st.markdown("**Veri kapsamı**")
        st.info("Maç sonu ve yarı tahminleri geçmiş skor dağılımlarından hesaplanır. Yarı modelleri, ilgili ligde en az 20 devre skoru kaydı oluşunca devreye girer; kart istatistikleri arşivde bulunmadığı için kart tahmini üretilmez.")
    return forecast, corners


def render_recent_form(
    row: dict[str, Any], history: pd.DataFrame, team_names: dict[Any, str]
) -> None:
    """Show recent form and match logs for both teams without implying a forecast."""
    kickoff = row["kickoff"]
    home_id, away_id = row["home_team_id"], row["away_team_id"]
    home_recent = team_recent_matches(history, home_id, kickoff)
    away_recent = team_recent_matches(history, away_id, kickoff)
    home_stats, away_stats = summarize_team_form(home_recent, home_id), summarize_team_form(away_recent, away_id)
    st.markdown("#### Maç öncesi form · son 5 tamamlanmış maç")
    st.caption("Son 5, uygulama verisinde bulunan tüm lig ve kupa maçlarından seçilir; başlama saatinden önce tamamlanan kayıtlar kullanılır. Takip edilmeyen ligler dahil değildir.")
    home_col, away_col = st.columns(2)
    for col, name, stats, recent, team_id in (
        (home_col, row["home_name"], home_stats, home_recent, home_id),
        (away_col, row["away_name"], away_stats, away_recent, away_id),
    ):
        with col:
            st.markdown(f"**{name}**")
            if recent.empty:
                st.info("Bu takım için maç öncesi tamamlanmış geçmiş maç kaydı yok.")
                continue
            st.metric("Form (yeniden eskiye)", stats["form"], f"{len(recent)} maç")
            a, b = st.columns(2)
            a.metric("Maç başı gol", f"{stats['goals_for']:.2f} attı · {stats['goals_against']:.2f} yedi")
            b.metric("Maç başı puan", f"{stats['points']:.2f} / 3")
            if stats["xg_for"] is not None:
                c, d = st.columns(2)
                c.metric("Ortalama xG", f"{stats['xg_for']:.2f}")
                d.metric("Rakibe verilen xG", f"{stats['xg_against']:.2f}" if stats["xg_against"] is not None else "Veri yok")
            log = []
            for match in recent.to_dict("records"):
                is_home = int(match["home_team_id"]) == int(team_id)
                opponent_id = match["away_team_id"] if is_home else match["home_team_id"]
                scored = match["home_score"] if is_home else match["away_score"]
                conceded = match["away_score"] if is_home else match["home_score"]
                result = "G" if scored > conceded else "B" if scored == conceded else "M"
                match_date = pd.to_datetime(match["match_date"], utc=True, errors="coerce")
                log.append({
                    "Tarih": match_date.tz_convert(ISTANBUL).strftime("%d.%m.%Y") if pd.notna(match_date) else "—",
                    "Saha": "Ev" if is_home else "Dep",
                    "Rakip": team_names.get(opponent_id, "Rakip"),
                    "Skor": f"{scored}–{conceded}",
                    "Sonuç": result,
                })
            with st.expander(f"{name}: son maçların dökümü"):
                st.dataframe(pd.DataFrame(log), width="stretch", hide_index=True)


def build_precomputed_match_analysis(
    row: dict[str, Any],
    history: pd.DataFrame,
    recent_form_tuning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build display-ready match analysis without Streamlit rendering calls."""
    kickoff = row["kickoff"]
    league_id = int(row["league_id"])
    home_recent = team_recent_matches(history, row["home_team_id"], kickoff, league_id)
    away_recent = team_recent_matches(history, row["away_team_id"], kickoff, league_id)
    history_by_id = {
        int(match["id"]): match
        for match in (*home_recent.to_dict("records"), *away_recent.to_dict("records"))
    }
    return {
        "history": list(history_by_id.values()),
        "forecast": model_match_forecast(row, history, recent_form_tuning),
        "corners": model_corner_forecast(row, history),
        "halves": {
            str(half): model_half_forecast(row, history, half=half)
            for half in (1, 2)
        },
    }


def _cached_analysis_for_match(
    record: dict[str, Any] | None, row: dict[str, Any]
) -> dict[str, Any] | None:
    if not record or record.get("model_version") != ANALYSIS_MODEL_VERSION:
        return None
    try:
        if any(
            int(record.get(key, -1)) != int(row[key])
            for key in ("league_id", "home_team_id", "away_team_id")
        ):
            return None
        cached_date = pd.to_datetime(record.get("match_date"), utc=True, errors="coerce")
        fixture_date = pd.to_datetime(row.get("match_date"), utc=True, errors="coerce")
        if pd.isna(cached_date) or pd.isna(fixture_date) or cached_date != fixture_date:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    analysis = record.get("analysis_json")
    if (
        not isinstance(analysis, dict)
        or not isinstance(analysis.get("history"), list)
        or not isinstance(analysis.get("halves"), dict)
    ):
        return None
    return analysis


def render_tactical_match_readout(
    row: dict[str, Any], history: pd.DataFrame, forecast: dict[str, Any] | None,
    precomputed_risks: dict[str, Any] | None = None,
    ai_risks_stale: bool = False,
) -> None:
    """Summarize each fixture from its pre-match form and independent goal model."""
    st.markdown("#### Taktik eşleşme ve senaryolar")
    if forecast is None:
        st.info("Bu eşleşme için yeterli maç geçmişi bulunmadığından veriye dayalı senaryo üretilemedi.")
        return

    home_id, away_id = row["home_team_id"], row["away_team_id"]
    home_recent = team_recent_matches(history, home_id, row["kickoff"])
    away_recent = team_recent_matches(history, away_id, row["kickoff"])
    home_form = summarize_team_form(home_recent, home_id)
    away_form = summarize_team_form(away_recent, away_id)
    home_xg, away_xg = forecast["expected_home"], forecast["expected_away"]
    home_p, draw_p, away_p = forecast["home_win"], forecast["draw"], forecast["away_win"]
    btts_no = 1 - forecast["btts"]

    home_name, away_name = row["home_name"], row["away_name"]
    total_xg = home_xg + away_xg
    st.markdown("**Takımların son maçları**")
    form_rows = []
    for name, team_form, recent in (
        (home_name, home_form, home_recent),
        (away_name, away_form, away_recent),
    ):
        form_rows.append({
            "Takım": name,
            "Sonuçlar (yeniden eskiye)": team_form["form"],
            "Maç sayısı": len(recent),
            "Puan / maç": f"{team_form['points']:.2f}" if team_form["points"] is not None else "Veri yok",
            "Gol attı / yedi / maç": (
                f"{team_form['goals_for']:.1f} / {team_form['goals_against']:.1f}"
                if team_form["goals_for"] is not None else "Veri yok"
            ),
            "xG / maç": f"{team_form['xg_for']:.2f}" if team_form["xg_for"] is not None else "Veri yok",
        })
    st.dataframe(pd.DataFrame(form_rows), width="stretch", hide_index=True)
    st.caption("G: galibiyet · B: beraberlik · M: mağlubiyet. xG, geçmiş maçlardaki gol fırsatlarının kalitesinden hesaplanan beklenen gol değeridir.")

    st.markdown("**Modelin maç tahmini**")
    home_metric, draw_metric, away_metric, goals_metric, btts_metric = st.columns(5)
    home_metric.metric(f"{home_name} kazanır", f"{home_p:.0%}")
    draw_metric.metric("Beraberlik", f"{draw_p:.0%}")
    away_metric.metric(f"{away_name} kazanır", f"{away_p:.0%}")
    goals_metric.metric("Toplam gol beklentisi", f"{total_xg:.2f}")
    btts_metric.metric("İki takım da gol atar", f"{forecast['btts']:.0%}")
    st.caption(
        f"Takım başına beklenen gol: {home_name} {home_xg:.2f} · {away_name} {away_xg:.2f}. "
        f"En olası tek skor {forecast['most_likely_score']}; bu skorun kesin veya yüksek olasılıklı olduğu anlamına gelmez."
    )
    strongest_outcome, strongest_probability = max(
        ((home_name, home_p), ("Beraberlik", draw_p), (away_name, away_p)),
        key=lambda item: item[1],
    )
    st.info(
        f"Kısa özet: Modelde en yüksek maç sonucu olasılığı {strongest_outcome} için "
        f"{strongest_probability:.0%}. Bu, sonucun garanti olduğu anlamına gelmez."
    )
    with st.expander("Bu tahminleri nasıl okumalıyım?"):
        st.markdown(
            "- **Maç sonucu yüzdeleri** ev sahibi galibiyeti, beraberlik ve deplasman galibiyetinin model olasılıklarıdır; toplamları yaklaşık %100 eder.\n"
            "- **Toplam gol beklentisi** kesin skor değildir; geçmiş verilerden hesaplanan ortalama gol sayısıdır.\n"
            "- **İki takım da gol atar** yüzdesi, iki takımın da en az bir gol bulma olasılığıdır.\n"
            "- **En olası tek skor**, olası skorlar içindeki en yüksek değerdir; tek başına güçlü bir kesinlik göstermez.\n"
            "- Son maç sonuçları geçmiş performanstır. Bunlar model tahminiyle aynı şey değildir."
        )
    matrix = forecast["score_matrix"]
    def probability(predicate: Any) -> float:
        return sum(
            matrix[h][a]
            for h in range(len(matrix))
            for a in range(len(matrix[h]))
            if predicate(h, a)
        )

    candidates = [
        ("1X", home_p + draw_p, "Ev sahibi kazanır veya maç berabere biter."),
        ("X2", away_p + draw_p, "Deplasman kazanır veya maç berabere biter."),
        ("12", home_p + away_p, "Maçta kazanan çıkar; beraberlik olmaz."),
        (f"Maç sonucu 1 · {home_name}", home_p, f"Model ev sahibine {home_p:.0%} galibiyet olasılığı veriyor."),
        ("Beraberlik", draw_p, f"Beraberlik olasılığı {draw_p:.0%}; iki takımın beklenen golleri {home_xg:.2f}–{away_xg:.2f}."),
        (f"Maç sonucu 2 · {away_name}", away_p, f"Model deplasman galibiyetini {away_p:.0%} hesaplıyor."),
        ("0,5 gol üst", probability(lambda h, a: h + a >= 1), "Maçta en az bir gol çıkar."),
        ("0,5 gol alt", probability(lambda h, a: h + a == 0), "Maç golsüz berabere biter."),
        ("1,5 gol üst", probability(lambda h, a: h + a >= 2), f"İki veya daha fazla gol gerekir; beklenen toplam gol {total_xg:.2f}."),
        ("1,5 gol alt", probability(lambda h, a: h + a <= 1), "Maçta en fazla bir gol çıkar."),
        ("2,5 gol üst", probability(lambda h, a: h + a >= 3), f"En az üç gol gerekir; beklenen toplam gol {total_xg:.2f}."),
        ("2,5 gol alt", probability(lambda h, a: h + a <= 2), "En fazla iki gol çıkması gerekir."),
        ("3,5 gol üst", probability(lambda h, a: h + a >= 4), "Maçta en az dört gol çıkar."),
        ("3,5 gol alt", probability(lambda h, a: h + a <= 3), "Dört veya daha fazla gol çıkmaması gerekir."),
        ("4,5 gol üst", probability(lambda h, a: h + a >= 5), "Maçta en az beş gol çıkar."),
        ("4,5 gol alt", probability(lambda h, a: h + a <= 4), "Maçta en fazla dört gol çıkar."),
        ("Karşılıklı gol · Var", forecast["btts"], f"İki takımın da gol bulma olasılığı {forecast['btts']:.0%}."),
        ("Karşılıklı gol · Yok", btts_no, f"En az bir takımın gol bulamama olasılığı {btts_no:.0%}."),
        (f"{home_name} 0,5 gol üst", probability(lambda h, a: h >= 1), f"Ev sahibinin en az bir gol bulma ihtimali; beklenen gol {home_xg:.2f}."),
        (f"{home_name} 0,5 gol alt", probability(lambda h, a: h == 0), f"Ev sahibinin gol bulamama olasılığı; beklenen gol {home_xg:.2f}."),
        (f"{home_name} 1,5 gol üst", probability(lambda h, a: h >= 2), f"Ev sahibinin en az iki gol bulması gerekir; beklenen gol {home_xg:.2f}."),
        (f"{home_name} 1,5 gol alt", probability(lambda h, a: h <= 1), f"Ev sahibi en fazla bir gol atar; beklenen gol {home_xg:.2f}."),
        (f"{home_name} 2,5 gol üst", probability(lambda h, a: h >= 3), f"Ev sahibinin en az üç gol bulması gerekir; beklenen gol {home_xg:.2f}."),
        (f"{away_name} 0,5 gol üst", probability(lambda h, a: a >= 1), f"Deplasmanın en az bir gol bulma ihtimali; beklenen gol {away_xg:.2f}."),
        (f"{away_name} 0,5 gol alt", probability(lambda h, a: a == 0), f"Deplasmanın gol bulamama olasılığı; beklenen gol {away_xg:.2f}."),
        (f"{away_name} 1,5 gol üst", probability(lambda h, a: a >= 2), f"Deplasmanın en az iki gol bulması gerekir; beklenen gol {away_xg:.2f}."),
        (f"{away_name} 1,5 gol alt", probability(lambda h, a: a <= 1), f"Deplasman en fazla bir gol atar; beklenen gol {away_xg:.2f}."),
        (f"{away_name} 2,5 gol üst", probability(lambda h, a: a >= 3), f"Deplasmanın en az üç gol bulması gerekir; beklenen gol {away_xg:.2f}."),
        (f"{home_name} kazanır ve KG Yok", probability(lambda h, a: h > a and a == 0), "Ev sahibinin galibiyetiyle birlikte deplasmanın gol atamaması gerekir."),
        (f"{away_name} kazanır ve KG Yok", probability(lambda h, a: a > h and h == 0), "Deplasman galibiyetiyle birlikte ev sahibinin gol atamaması gerekir."),
        (f"{home_name} kazanır ve 2,5 üst", probability(lambda h, a: h > a and h + a >= 3), "Ev sahibi kazanmalı ve maçta en az üç gol çıkmalı."),
        (f"{away_name} kazanır ve 2,5 üst", probability(lambda h, a: a > h and h + a >= 3), "Deplasman kazanmalı ve maçta en az üç gol çıkmalı."),
        ("1X ve 1,5 gol üst", probability(lambda h, a: h >= a and h + a >= 2), "Ev sahibi yenilmez ve maçta en az iki gol çıkar."),
        ("X2 ve 1,5 gol üst", probability(lambda h, a: a >= h and h + a >= 2), "Deplasman yenilmez ve maçta en az iki gol çıkar."),
        ("1X ve 3,5 gol alt", probability(lambda h, a: h >= a and h + a <= 3), "Ev sahibi yenilmez ve maçta en fazla üç gol çıkar."),
        ("X2 ve 3,5 gol alt", probability(lambda h, a: a >= h and h + a <= 3), "Deplasman yenilmez ve maçta en fazla üç gol çıkar."),
    ]
    candidates.extend([
        (f"Tam skor {forecast['most_likely_score']}", probability(
            lambda h, a: f"{h}-{a}" == str(forecast["most_likely_score"]).replace("–", "-").replace(":", "-")
        ), "Model matrisinde en yüksek olasılığa sahip tek skor."),
    ])
    scorelines = sorted(
        (
            (float(matrix[h][a]), h, a)
            for h in range(len(matrix))
            for a in range(len(matrix[h]))
        ),
        reverse=True,
    )[:5]
    candidates.extend(
        (f"Tam skor {h}-{a}", probability(lambda home_goals, away_goals, h=h, a=a: home_goals == h and away_goals == a), "Model skor dağılımında öne çıkan sonuç.")
        for _, h, a in scorelines
    )
    candidate_probabilities = {label: chance for label, chance, _ in candidates}
    ai_risks = precomputed_risks or {}
    profiles = (
        (
            "Görece daha olası",
            "low",
            "Temkinli profil · model olasılığı görece yüksek seçimler",
        ),
        (
            "Dengeli risk",
            "medium",
            "Dengeli profil · olasılık ve maç senaryosu birlikte değerlendirilir",
        ),
    )

    def render_risk_profile(
        title: str, profile: str, explanation: str
    ) -> None:
        selections = ai_risks.get(profile, [])
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(explanation)
            if ai_risks_stale and selections:
                st.warning(
                    "Bu seçimler yorum hazırlanırken kayıtlı oranlara dayanıyor; oranlar değişmiş olabilir.",
                    icon="⚠️",
                )
            for selection in selections:
                label = selection["market"]
                chance = selection.get(
                    "model_probability", candidate_probabilities.get(label)
                )
                st.markdown(
                    f"**{label}**"
                    + (f" · `%{chance * 100:.1f}`" if chance is not None else "")
                )
                st.write(selection["reason"])

    populated_profiles = [
        profile
        for profile in profiles
        if ai_risks.get(profile[1], [])
    ]
    if len(populated_profiles) == 2:
        risk_columns = st.columns(2)
        for column, profile in zip(risk_columns, populated_profiles):
            with column:
                render_risk_profile(*profile)
    elif populated_profiles:
        render_risk_profile(*populated_profiles[0])

    empty_profiles = [
        profile for profile in profiles if not ai_risks.get(profile[1], [])
    ]
    if empty_profiles:
        empty_messages = []
        for title, profile, _ in empty_profiles:
            if ai_risks_stale:
                message = (
                    f"{title}: oranlar yorumdan sonra değişti; eski seçimler güncellenene kadar gizli."
                )
            elif precomputed_risks is not None:
                message = f"{title}: doğrulanmış AI seçimi üretilemedi."
            else:
                message = f"{title}: AI seçimi henüz hazırlanmadı."
            empty_messages.append(message)
        st.caption(" · ".join(empty_messages))
    st.caption("Senaryolar tahmin garantisi veya bahis tavsiyesi değildir. Birleşik koşulların gerçekleşme olasılığı daha düşüktür; maç önü kadro ve sakatlık bilgileri bu model özetinde yer almaz.")


def render_analysis(
    matches_data: list[dict[str, Any]],
    quotes_data: list[dict[str, Any]],
    analyses_data: list[dict[str, Any]],
    teams: pd.DataFrame,
    leagues: pd.DataFrame,
    match_day: date,
) -> None:
    matches = pd.DataFrame(matches_data)
    if matches.empty:
        st.info(f"{match_day:%d.%m.%Y} için kayıtlı maç bulunamadı.")
        return
    team_names = dict(zip(teams.get("id", []), teams.get("name", []))) if not teams.empty else {}
    league_names = dict(zip(leagues.get("id", []), leagues.get("name", []))) if not leagues.empty else {}
    league_countries = dict(zip(leagues.get("id", []), leagues.get("country", []))) if not leagues.empty else {}
    latest: dict[int, dict[str, Any]] = {}
    for quote in sorted(quotes_data, key=lambda q: str(q.get("captured_at", ""))):
        try:
            latest[int(quote["match_id"])] = quote
        except (KeyError, TypeError, ValueError):
            continue
    analyses_by_id = {
        int(record["match_id"]): record
        for record in analyses_data
        if record.get("match_id") is not None
    }

    matches["home_name"] = matches["home_team_id"].map(team_names).fillna("Ev sahibi")
    matches["away_name"] = matches["away_team_id"].map(team_names).fillna("Deplasman")
    matches["league_name"] = matches["league_id"].map(league_names).fillna("Lig bilgisi yok")
    matches["league_name"] = matches["league_name"].map(lambda name: LEAGUE_NAMES_TR.get(name, name))
    matches["country_name"] = matches["league_id"].map(league_countries).fillna("").map(lambda country: COUNTRY_NAMES_TR.get(country, country))
    matches["league_label"] = matches.apply(lambda row: f"{row['country_name']} · {row['league_name']}" if row["country_name"] else row["league_name"], axis=1)
    matches["kickoff"] = pd.to_datetime(matches["match_date"], utc=True, errors="coerce").dt.tz_convert(ISTANBUL)
    now = pd.Timestamp.now(tz=ISTANBUL)
    live_or_finished = matches["status"].fillna("").astype(str).str.casefold().isin(
        {"live", "finished", *NON_PLAYABLE_MATCH_STATUSES}
    )
    kickoff_reached = matches["kickoff"].notna() & (matches["kickoff"] <= now)
    matches = matches[~(live_or_finished | kickoff_reached)].copy()
    left, right, third = st.columns([1, 1, 2])
    with left:
        league_filter = st.selectbox("Lig", ["Tüm ligler", *sorted(matches["league_label"].unique())])
    with right:
        coverage = st.selectbox("Oran durumu", ["Tüm maçlar", "Oranı olanlar", "Oranı olmayanlar"])
    with third:
        search = st.text_input("Takım ara", placeholder="Takım adı yazın")
    filtered = matches.copy()
    if league_filter != "Tüm ligler":
        filtered = filtered[filtered["league_label"] == league_filter]
    if search.strip():
        normalize_i = str.maketrans({"İ": "i", "ı": "i"})
        q = search.strip().translate(normalize_i).casefold()
        filtered = filtered[
            filtered["home_name"].str.translate(normalize_i).str.casefold().str.contains(q, regex=False, na=False)
            | filtered["away_name"].str.translate(normalize_i).str.casefold().str.contains(q, regex=False, na=False)
        ]
    if coverage == "Oranı olanlar":
        filtered = filtered[filtered["id"].map(lambda x: int(x) in latest)]
    elif coverage == "Oranı olmayanlar":
        filtered = filtered[~filtered["id"].map(lambda x: int(x) in latest)]

    daily_match_ids = {int(match_id) for match_id in matches["id"]}
    quoted_ids = {int(row["match_id"]) for row in quotes_data if row.get("match_id") is not None} & daily_match_ids
    market_count = sum(
        len(unpack_payload(quote.get("odds")).get("markets", []))
        for match_id, quote in latest.items()
        if match_id in daily_match_ids
    )
    a, b, c, d = st.columns(4)
    a.metric("Filtreye uyan maç", f"{len(filtered)}")
    b.metric("Gün toplamı · oranlı", f"{len(quoted_ids)} / {len(matches)}", help="Oran kapsamı, seçili filtreye değil günün tüm maçlarına göredir.")
    c.metric("Gün toplamı · oransız", f"{len(matches) - len(quoted_ids)}", help="Oran kapsamı, seçili filtreye değil günün tüm maçlarına göredir.")
    d.metric("Mevcut market satırı", f"{market_count}")
    capture_times = pd.to_datetime(
        [quote.get("captured_at") for quote in quotes_data], utc=True, errors="coerce"
    ).dropna()
    if not capture_times.empty:
        last_capture = capture_times.max().tz_convert(ISTANBUL).strftime("%d.%m.%Y %H:%M")
        st.caption(
            f"Seçili gün için son oran kaydı: {last_capture} (İstanbul). "
            "Oran kaydı olmayan maç kaynakta bulunmuyor veya henüz eşleşmemiş olabilir."
        )
    else:
        st.caption("Seçili gün için henüz oran kaydı yok; maçlar kaynakta bulunmuyor veya eşleşmemiş olabilir.")
    st.caption("Piyasa yüzdeleri, market içindeki IdDaa oranlarının marjdan arındırılmış karşılığıdır; bağımsız model tahmini değildir.")
    st.divider()

    if filtered.empty:
        st.info("Bu filtrelerle eşleşen maç yok.")
        return
    for row in filtered.sort_values("kickoff", na_position="last").to_dict("records"):
        match_id = int(row["id"])
        row["iddaa_odds_quote"] = latest.get(match_id)
        kickoff = row["kickoff"]
        time_text = kickoff.strftime("%H:%M") if pd.notna(kickoff) else "Saat bilgisi yok"
        match_expander = st.expander(
            f"{time_text}  ·  {row['home_name']} — {row['away_name']}  ·  {row['league_label']}",
            expanded=False,
            key=f"match_{match_id}",
            on_change="rerun",
        )
        if not match_expander.open:
            continue
        with match_expander:
            cached_record = analyses_by_id.get(match_id)
            cached_analysis = _cached_analysis_for_match(cached_record, row)
            raw_odds_quote = row.get("iddaa_odds_quote")
            odds_quote = raw_odds_quote if isinstance(raw_odds_quote, dict) else {}
            odds_revision = iddaa_odds_revision(odds_quote)
            commentary_has_current_odds = (
                cached_analysis is not None
                and cached_analysis.get("commentary_odds_revision") == odds_revision
            )
            if cached_analysis and cached_analysis.get("ai_analysis") and not commentary_has_current_odds:
                st.caption(
                    "Oranlar AI yorumu oluşturulduktan sonra güncellenmiş; yorumdaki oran bilgisi güncel olmayabilir."
                )
            history = pd.DataFrame()
            if cached_analysis is not None:
                history = pd.DataFrame(cached_analysis["history"])
                if not history.empty:
                    history["match_date"] = pd.to_datetime(history["match_date"], utc=True, errors="coerce")
                    for column in ("id", "league_id", "home_team_id", "away_team_id", "home_score", "away_score", "home_halftime_score", "away_halftime_score", "home_corners", "away_corners", "home_shots", "away_shots", "home_shots_on_target", "away_shots_on_target", "home_possession", "away_possession"):
                        if column in history:
                            history[column] = pd.to_numeric(history[column], errors="coerce")
                calculated_at = pd.to_datetime(cached_record.get("calculated_at"), utc=True, errors="coerce")
                if pd.notna(calculated_at):
                    st.caption(f"Analiz zamanı · {calculated_at.tz_convert(ISTANBUL):%d.%m.%Y %H:%M} (İstanbul)")
            else:
                try:
                    history_data = load_league_match_history(int(row["league_id"]))
                    team_history = load_recent_team_matches(
                        int(row["league_id"]),
                        (int(row["home_team_id"]), int(row["away_team_id"])),
                        row["kickoff"].isoformat(),
                    )
                    history_by_id = {int(match["id"]): match for match in history_data}
                    history_by_id.update(
                        (int(match["id"]), match) for match in team_history
                    )
                    history = pd.DataFrame(history_by_id.values())
                    if not history.empty:
                        history["match_date"] = pd.to_datetime(history["match_date"], utc=True, errors="coerce")
                        history = history[history["match_date"] < row["kickoff"]].copy()
                        for column in ("id", "league_id", "home_team_id", "away_team_id", "home_score", "away_score", "home_halftime_score", "away_halftime_score", "home_corners", "away_corners", "home_shots", "away_shots", "home_shots_on_target", "away_shots_on_target", "home_possession", "away_possession"):
                            if column in history:
                                history[column] = pd.to_numeric(history[column], errors="coerce")
                except Exception as exc:
                    st.warning(f"Geçmiş maçlar yüklenemedi; model tahmini ve form analizi gösterilemiyor: {exc}")
                st.caption("Bu maçın gece analiz önbelleği yok; geçmiş ve tahmin şimdi hazırlanıyor.")
            form_history = pd.DataFrame()
            try:
                all_team_history = load_recent_team_matches(
                    None,
                    (int(row["home_team_id"]), int(row["away_team_id"])),
                    row["kickoff"].isoformat(),
                    # Use a fresh cache key after the tracked-league history
                    # was expanded; display helpers still select exactly five.
                    limit=6,
                )
                if all_team_history:
                    form_history = pd.DataFrame(all_team_history)
                    form_history["match_date"] = pd.to_datetime(
                        form_history["match_date"], utc=True, errors="coerce"
                    )
                    for column in ("id", "league_id", "home_team_id", "away_team_id", "home_score", "away_score"):
                        if column in form_history:
                            form_history[column] = pd.to_numeric(form_history[column], errors="coerce")
            except Exception as exc:
                form_history = history.copy()
                st.caption(f"Tüm liglerdeki son maçlar alınamadı; analiz önbelleği kullanılıyor: {exc}")
            try:
                prior_matches = load_previous_team_match_history(
                    (int(row["home_team_id"]), int(row["away_team_id"])),
                    row["kickoff"].isoformat(),
                )
                prior_match_ids = previous_match_ids_for_fixture(
                    row, pd.DataFrame(prior_matches)
                )
                prior_lineups = load_fixture_lineups_for_matches(
                    tuple(prior_match_ids.values())
                )
                prior_dates = {
                    int(item["id"]): pd.to_datetime(item["match_date"], utc=True).isoformat()
                    for item in prior_matches
                    if item.get("id") is not None and item.get("match_date") is not None
                }
                prior_competitions = {
                    int(item["id"]): league_names.get(int(item["league_id"]))
                    for item in prior_matches
                    if item.get("id") is not None and item.get("league_id") is not None
                }
                row["previous_fixture_lineups"] = [
                    lineup | {
                        "previous_match_date": prior_dates.get(int(lineup["match_id"])),
                        "previous_competition": prior_competitions.get(int(lineup["match_id"])),
                    }
                    for lineup in prior_lineups
                ]
            except Exception as exc:
                row["previous_fixture_lineups"] = []
                st.caption(f"Önceki maç kadro verisi alınamadı: {exc}")
            meta, status_col = st.columns([4, 1])
            meta.caption(row["league_name"])
            status = str(row.get("status") or "")
            status_col.caption("Planlandı" if status == "scheduled" else status.replace("_", " ").title())
            render_confirmed_lineups(row)
            model_forecast, _ = render_model_forecast(
                row, history, [], precomputed=cached_analysis, show_details=False
            )
            render_match_data_coverage(
                row, history, cached_analysis, model_forecast
            )
            st.divider()
            render_tactical_match_readout(
                row,
                form_history,
                model_forecast,
                precomputed_risks=(
                    (cached_analysis or {}).get("ai_risk_selections")
                ),
                ai_risks_stale=(
                    cached_analysis is not None
                    and bool((cached_analysis or {}).get("ai_risk_selections"))
                    and not commentary_has_current_odds
                ),
            )
            if model_forecast is not None:
                render_ai_match_analysis(
                    row,
                    history,
                    model_forecast,
                    match_id,
                    precomputed_analysis=(cached_analysis or {}).get("ai_analysis"),
                    precomputed_halves=(cached_analysis or {}).get("halves"),
                )
            st.divider()
            render_recent_form(row, form_history, team_names)
            st.divider()


def render_match_data_coverage(
    row: dict[str, Any],
    history: pd.DataFrame,
    precomputed: dict[str, Any] | None,
    forecast: dict[str, Any] | None,
) -> None:
    """Show observed sample sizes and data recency for each match card."""
    kickoff = pd.to_datetime(
        row.get("kickoff") or row.get("match_date"), utc=True, errors="coerce"
    )
    if pd.isna(kickoff):
        return
    teams = (
        (int(row["home_team_id"]), str(row.get("home_name") or "Ev sahibi")),
        (int(row["away_team_id"]), str(row.get("away_name") or "Deplasman")),
    )
    metric_columns = {
        "Devre skoru": ("home_halftime_score", "away_halftime_score"),
        "xG": ("home_xg", "away_xg"),
        "xA": ("home_xa", "away_xa"),
        "Korner": ("home_corners", "away_corners"),
        "Şut": ("home_shots", "away_shots"),
        "İsabetli şut": ("home_shots_on_target", "away_shots_on_target"),
        "Topa sahip olma": ("home_possession", "away_possession"),
    }
    if history.empty:
        prior = pd.DataFrame(
            columns=[
                "id", "league_id", "match_date", "home_team_id", "away_team_id",
                *[column for pair in metric_columns.values() for column in pair],
            ]
        )
    else:
        prior = history[
            (pd.to_numeric(history.get("league_id"), errors="coerce") == int(row["league_id"]))
            & (pd.to_datetime(history.get("match_date"), utc=True, errors="coerce") < kickoff)
        ]
    rows = []
    latest_dates: list[tuple[str, pd.Timestamp]] = []
    for team_id, team_name in teams:
        team_history = prior[
            (pd.to_numeric(prior.get("home_team_id"), errors="coerce") == team_id)
            | (pd.to_numeric(prior.get("away_team_id"), errors="coerce") == team_id)
        ].sort_values(["match_date", "id"], ascending=False).head(5)
        recent_count = len(team_history)
        if recent_count:
            if "expected_metrics_checked_at" in team_history.columns:
                check_time_by_match = {
                    int(item["id"]): item.get("expected_metrics_checked_at")
                    for item in team_history.to_dict("records")
                    if item.get("id") is not None
                }
            else:
                check_time_by_match = load_match_statistics_check_times(
                    tuple(
                        int(match_id)
                        for match_id in team_history["id"]
                        if pd.notna(match_id)
                    )
                )
            checked_count = sum(
                pd.notna(check_time_by_match.get(int(match_id)))
                for match_id in team_history["id"]
                if pd.notna(match_id)
            )
        else:
            checked_count = 0
        latest_match = (
            pd.to_datetime(team_history.iloc[0].get("match_date"), utc=True, errors="coerce")
            if recent_count else pd.NaT
        )
        if pd.notna(latest_match):
            latest_dates.append((team_name, latest_match))
        coverage = {
            "Skor": recent_count,
            "Devre skoru": 0,
            "xG": 0,
            "xA": 0,
            "Korner": 0,
            "Şut": 0,
            "İsabetli şut": 0,
            "Topa sahip olma": 0,
        }
        for match in team_history.to_dict("records"):
            is_home = int(match.get("home_team_id", -1)) == team_id
            if (
                _optional_data_number(match.get("home_halftime_score")) is not None
                and _optional_data_number(match.get("away_halftime_score")) is not None
            ):
                coverage["Devre skoru"] += 1
            for label, (home_column, away_column) in metric_columns.items():
                if label == "Devre skoru":
                    continue
                column = home_column if is_home else away_column
                if _optional_data_number(match.get(column)) is not None:
                    coverage[label] += 1
        rows.append(
            {
                "Takım": team_name,
                "Son 5 tamamlanmış maç": f"{recent_count}/5",
                "API istatistik kontrolü": (
                    f"{checked_count}/{recent_count}" if recent_count else "0/0"
                ),
                "Skor": f"{coverage['Skor']}/{recent_count}" if recent_count else "0/0",
                "Devre": f"{coverage['Devre skoru']}/{recent_count}" if recent_count else "0/0",
                "xG": f"{coverage['xG']}/{recent_count}" if recent_count else "0/0",
                "xA": f"{coverage['xA']}/{recent_count}" if recent_count else "0/0",
                "Korner": f"{coverage['Korner']}/{recent_count}" if recent_count else "0/0",
                "Şut": f"{coverage['Şut']}/{recent_count}" if recent_count else "0/0",
                "İsabetli şut": f"{coverage['İsabetli şut']}/{recent_count}" if recent_count else "0/0",
                "Topa sahip olma": f"{coverage['Topa sahip olma']}/{recent_count}" if recent_count else "0/0",
            }
        )
    with st.expander("Veri kapsamı ve güncelliği", expanded=False):
        st.caption(
            "Her ölçüm, son 5 tamamlanmış maçtaki gerçek kayıt sayısını gösterir. "
            "API istatistik kontrolü, istatistik uç noktasının bu maç için sorgulanıp sorgulanmadığını belirtir; "
            "kontrol edilmiş maçta boş alan, son API yanıtında o ölçümün gelmediği anlamına gelir. "
            "xA şu ana kadar API-Football arşivindeki maçlarda dönmedi."
        )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        model_history = int((forecast or {}).get("history_count") or 0)
        st.caption(f"Maç sonu Poisson modeli: {model_history} geçmiş lig maçı.")
        halves = (precomputed or {}).get("halves") or {}
        for half, label in ((1, "İlk yarı"), (2, "İkinci yarı")):
            half_forecast = halves.get(str(half))
            if precomputed is None:
                half_forecast = model_half_forecast(row, history, half=half)
            if half_forecast:
                sample = int(half_forecast.get("history_count") or 0)
                st.caption(
                    f"{label} tahmini: {sample} geçmiş devre skoru · 20 kayıt eşiği sağlandı."
                )
            else:
                st.caption(
                    f"{label} tahmini üretilemedi · modelin 20 geçmiş devre skoru eşiği karşılanmadı."
                )
        recent_history_dates = [match_date for _, match_date in latest_dates]
        if recent_history_dates:
            latest = max(recent_history_dates).tz_convert(ISTANBUL)
            age_days = max(0, int((kickoff - latest.tz_convert("UTC")).total_seconds() // 86400))
            st.caption(
                f"Takımların son tamamlanmış maçlarından en günceli: "
                f"{latest:%d.%m.%Y %H:%M} TSI · maç gününe göre {age_days} gün önce."
            )
        else:
            st.caption("Bu eşleşme için maç öncesi tamamlanmış takım geçmişi bulunamadı.")
        lineup_context = confirmed_lineup_context(row)
        projected_context = previous_lineup_context(row)
        confirmed_count = len((lineup_context or {}).get("teams", []))
        projected_count = len((projected_context or {}).get("teams", []))
        st.caption(
            f"Kadro kapsamı: {confirmed_count}/2 bu maç için doğrulanmış · "
            f"{projected_count}/2 önceki maçtan tahmin edilebilen takım."
        )


def _optional_data_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def render_confirmed_lineups(row: dict[str, Any]) -> None:
    """Show official lineups or clearly labeled previous-match projections."""
    confirmed = confirmed_lineup_context(row)
    projected = previous_lineup_context(row)
    previous_reference = previous_lineup_context(row, include_confirmed=True)
    previous_by_team = {
        lineup["team"]: lineup
        for lineup in (previous_reference or {}).get("teams", [])
    }
    teams = [
        (lineup, "confirmed")
        for lineup in (confirmed or {}).get("teams", [])
    ] + [
        (lineup, "previous")
        for lineup in (projected or {}).get("teams", [])
    ]
    if not teams:
        return
    source_label = (
        "Kesinleşen kadrolar ve önceki maçtan tahmin"
        if confirmed and projected
        else "Kesinleşen kadrolar"
        if confirmed
        else "Önceki maçtan tahmini kadro"
    )
    with st.expander(source_label, expanded=False):
        if projected:
            st.caption(
                "Önceki maçtan alınan liste bugünkü kesin kadro değildir; sakatlık, ceza "
                "ve rotasyon nedeniyle değişebilir."
            )
        for lineup, source in teams:
            st.markdown(f"**{lineup['team']}** · {lineup.get('formation') or 'Diziliş bilgisi yok'}")
            starters = lineup.get("starters") or []
            substitutes = lineup.get("substitutes") or []
            starter_names = [str(player.get("name") or "") for player in starters if isinstance(player, dict)]
            substitute_names = [str(player.get("name") or "") for player in substitutes if isinstance(player, dict)]
            st.write("İlk 11: " + (", ".join(name for name in starter_names if name) or "Veri yok"))
            if substitute_names:
                st.write("Yedekler: " + ", ".join(name for name in substitute_names if name))
            confirmed_at = pd.to_datetime(lineup.get("confirmed_at"), utc=True, errors="coerce")
            if source == "confirmed" and pd.notna(confirmed_at):
                local_time = confirmed_at.tz_convert(ISTANBUL).strftime("%d.%m.%Y %H:%M")
                st.caption(f"API-Football · {local_time} TSI itibarıyla doğrulandı")
            if source == "confirmed" and lineup["team"] in previous_by_team:
                previous_starters = previous_by_team[lineup["team"]].get("starters") or []

                def player_identity(player: dict[str, Any]) -> str:
                    player_id = player.get("id")
                    return f"id:{player_id}" if player_id is not None else str(
                        player.get("name") or ""
                    ).strip().casefold()

                previous_by_identity = {
                    player_identity(player): str(player.get("name") or "")
                    for player in previous_starters
                    if isinstance(player, dict) and player_identity(player)
                }
                current_by_identity = {
                    player_identity(player): str(player.get("name") or "")
                    for player in starters
                    if isinstance(player, dict) and player_identity(player)
                }
                no_longer_starting = [
                    name
                    for identity, name in previous_by_identity.items()
                    if identity not in current_by_identity
                ]
                newly_starting = [
                    name
                    for identity, name in current_by_identity.items()
                    if identity not in previous_by_identity
                ]
                if no_longer_starting or newly_starting:
                    st.caption("İlk 11 değişikliği, bir önceki maça göre:")
                    if no_longer_starting:
                        st.write("Önceki ilk 11'den bu kez başlamayan: " + ", ".join(no_longer_starting))
                    if newly_starting:
                        st.write("Bu maçta başlayan, önceki ilk 11'de olmayan: " + ", ".join(newly_starting))
            previous_date = pd.to_datetime(
                lineup.get("previous_match_date"), utc=True, errors="coerce"
            )
            if pd.notna(previous_date):
                st.caption(
                    "Kaynak: bir önceki maç"
                    + (f" · {lineup['previous_competition']}" if lineup.get("previous_competition") else "")
                    + f" · {previous_date.tz_convert(ISTANBUL).strftime('%d.%m.%Y')}"
                )


_UNSUPPORTED_VALIDATION_CLAIM = re.compile(
    r"\b(?:log[\s-]*loss|brier(?:\s+(?:score|skoru))?|doğrulama|"
    r"değerlendirme\s+örneklem\w*|historical\s+model\s+evaluation|"
    r"held[_ -]?out|validation\s+matches|sample\s+size)\b",
    re.IGNORECASE,
)


def _hide_unsupported_validation_claims(
    analysis: str, *, validation_is_reportable: bool
) -> str:
    """Hide AI statements about historical scores when their sample is too small."""
    if validation_is_reportable:
        return analysis

    cleaned_lines = []
    for line in analysis.splitlines():
        if line.lstrip().startswith("#"):
            cleaned_lines.append(line)
            continue
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-ZĞİÖŞÜ])", line)
        supported = [
            sentence
            for sentence in sentences
            if not _UNSUPPORTED_VALIDATION_CLAIM.search(sentence)
        ]
        cleaned_lines.append(" ".join(supported))
    return "\n".join(cleaned_lines)


def render_ai_match_analysis(
    row: dict[str, Any],
    history: pd.DataFrame,
    forecast: dict[str, Any],
    match_id: int,
    precomputed_analysis: str | None = None,
    precomputed_halves: dict[str, Any] | None = None,
) -> None:
    """Generate an optional, session-cached AI interpretation for one match."""
    st.markdown("#### Yapay zekâ destekli detaylı yorum")
    st.caption(
        "Yapay zekâ, uygulamanın maç geçmişi ve Poisson olasılıklarını yorumlar; "
        "hesaplanmış model tahminlerini değiştirmez. Kadro bilgisi yoksa oyuncu veya sakatlık iddiası üretmez."
    )
    validation_matches = int(forecast.get("tuning_matches") or 0)
    result_log_loss = forecast.get("tuning_log_loss")
    baseline_log_loss = forecast.get("tuning_baseline_log_loss")
    validation_is_reportable = (
        validation_matches >= 30
        and result_log_loss is not None
        and baseline_log_loss is not None
    )
    if validation_is_reportable:
        st.caption(
            f"Geçmiş ayrılmış değerlendirme: {validation_matches} maç · "
            f"log-loss {float(result_log_loss):.3f} (sabit model: "
            f"{float(baseline_log_loss):.3f}; düşük değer daha iyi). "
            "Bu ölçüm mevcut maçın sonucunu garanti etmez."
        )
    else:
        st.caption("Modelin geçmiş doğrulama örneği bu maç için güvenilir performans özeti vermeye yetmiyor.")
    if precomputed_analysis:
        st.caption("Yapay zekâ destekli maç yorumu önceden oluşturuldu.")
        analysis_text = _hide_unsupported_validation_claims(
            precomputed_analysis,
            validation_is_reportable=validation_is_reportable,
        )
        sections = _split_ai_analysis_sections(analysis_text)
        if sections is None:
            st.markdown(analysis_text)
        else:
            summary = sections.pop("Özet", "")
            if summary:
                with st.container(border=True):
                    st.markdown("**Maç özeti**")
                    st.markdown(summary)
            section_order = (
                "Form ve Oyun Profili",
                "Öne Çıkan Senaryolar ve Pazarlar",
                "Varyans ve Risk Notu",
            )
            for heading in section_order:
                section_text = sections.get(heading)
                if section_text:
                    with st.expander(heading, expanded=False):
                        st.markdown(section_text)
    else:
        st.caption("Yapay zekâ yorumu gece iş akışında hazırlanacak; henüz hazır değil.")
        analysis_text = None
    if analysis_text:
        if not precomputed_analysis:
            st.markdown(analysis_text)
        render_ai_analysis_feedback(match_id, analysis_text)


_AI_ANALYSIS_HEADINGS = (
    "Özet",
    "Form ve Oyun Profili",
    "Öne Çıkan Senaryolar ve Pazarlar",
    "Varyans ve Risk Notu",
)


def _split_ai_analysis_sections(analysis: str) -> dict[str, str] | None:
    """Split current and legacy AI Markdown into known sections without losing text."""
    heading_pattern = re.compile(
        r"(?<!\S)(?:#{1,4}\s*)?(?:\*\*)?("
        + "|".join(re.escape(heading) for heading in _AI_ANALYSIS_HEADINGS)
        + r")(?:\*\*)?\s*:?\s*(?:\*\*)?\s*",
        flags=re.IGNORECASE,
    )
    matches = list(heading_pattern.finditer(analysis))
    if len(matches) < 2 or analysis[: matches[0].start()].strip():
        return None

    sections: dict[str, str] = {}
    canonical_headings = {heading.casefold(): heading for heading in _AI_ANALYSIS_HEADINGS}
    for index, match in enumerate(matches):
        canonical_heading = canonical_headings[match.group(1).casefold()]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(analysis)
        body = analysis[match.end() : end].strip()
        body = re.sub(r"(?:\s*\*\*)+$", "", body).strip()
        if body:
            existing = sections.get(canonical_heading)
            sections[canonical_heading] = (
                f"{existing}\n\n{body}" if existing else body
            )
    return sections or None


def render_ai_analysis_feedback(match_id: int, analysis: str) -> None:
    """Collect a minimal anonymous usefulness rating for one exact AI comment."""
    analysis_hash = hashlib.sha256(analysis.encode("utf-8")).hexdigest()
    state_key = f"ai_feedback_submitted_{match_id}_{analysis_hash[:12]}"
    if st.session_state.get(state_key):
        st.caption("Bu yorum için geri bildirimin alındı. Teşekkürler.")
        return
    st.caption("Yalnızca oy ve seçtiğin sorun etiketleri kaydedilir; yorum metni ve kişisel bilgi gönderilmez.")
    with st.form(f"ai_feedback_form_{match_id}_{analysis_hash[:12]}"):
        rating = st.radio(
            "Bu yorum bu maçı anlamana yardımcı oldu mu?",
            options=["Evet", "Geliştirilmeli"],
            index=None,
            horizontal=True,
        )
        issue_labels = {
            "generic": "Yorum fazla genel veya tekrarlı",
            "missing_data": "Önemli veri eksik",
            "unclear_reasoning": "Tahmin gerekçesi belirsiz",
            "data_error": "Bir istatistik hatalı görünüyor",
        }
        selected_labels = st.multiselect(
            "İstersen sorun başlığını seç",
            options=list(issue_labels.values()),
        )
        submitted = st.form_submit_button("Geri bildirimi gönder")
    if not submitted:
        return
    if rating is None:
        st.warning("Göndermeden önce yorumun yararlı olup olmadığını seç.")
        return
    session_id = st.session_state.setdefault(
        "ai_feedback_session_id", str(uuid4())
    )
    issue_codes = [
        code for code, label in issue_labels.items() if label in selected_labels
    ]
    try:
        submit_ai_analysis_feedback(
            match_id=match_id,
            model_version=ANALYSIS_MODEL_VERSION,
            analysis_hash=analysis_hash,
            session_id=session_id,
            helpful=rating == "Evet",
            issue_codes=issue_codes,
        )
    except Exception as exc:
        st.error(f"Geri bildirim kaydedilemedi: {exc}")
        return
    st.session_state[state_key] = True
    st.success("Geri bildirimin alındı. Teşekkürler.")


def _rank_coupon_candidates(
    candidates: list[dict[str, Any]], profile: str
) -> list[dict[str, Any]]:
    """Rank a profile's markets without changing its risk policy."""
    if profile == "low":
        return sorted(candidates, key=lambda item: item["probability"], reverse=True)
    return sorted(candidates, key=lambda item: abs(item["probability"] - 0.55))


def _coupon_ai_models() -> dict[str, str]:
    """Return provider models accepted by create_ai_coupon_runs."""
    return {
        "Google Gemini": "gemini-3.8-flash",
        "Groq": "openai/gpt-oss-20b",
        "NVIDIA NIM": NVIDIA_MODEL,
    }


def _render_coupon_odds(selections: list[dict[str, Any]]) -> list[float | None]:
    """Use the same creation-time prices for each leg and the whole card."""
    prices = [
        coupon_selection_odds(item.get("odds_quote"), item.get("settlement"))
        for item in selections
    ]
    total = coupon_total_odds(prices)
    st.metric("Kayıt anındaki toplam oran", f"{total:.2f}" if total is not None else "—")
    return prices


def render_auto_coupon(
    matches_data: list[dict[str, Any]],
    analyses_data: list[dict[str, Any]],
    teams: pd.DataFrame,
    selected_day: date,
    quotes_data: list[dict[str, Any]] | None = None,
) -> None:
    """Generate and render saved AI coupon variants from cached match analysis."""
    st.markdown(
        "<section class='hero'><div class='hero-kicker'>Kayıtlı maç yorumları ve model seçimleri</div>"
        "<h1>Yapay Zekâ Kuponları</h1><p>Mevcut maç yorumlarını inceleyen yapay zekâ iki alternatif hazırlar; kuponlar kaydedilir ve maç sonuçlandıkça değerlendirilir.</p></section>",
        unsafe_allow_html=True,
    )
    st.info(
        "Kupon oluşturma seçili günün mevcut AI maç yorumlarını kullanır; maç yorumlarını yeniden üretmez. "
        "İki kuponda aynı maçın aynı pazarı tekrarlanmaz. "
        "Kupon kartları model olasılığına dayalı istatistiksel tahmindir, kazanç garantisi değildir."
    )
    can_generate_as_user = is_coupon_generator_authorized()
    if not can_generate_as_user:
        st.info("Kupon üretimi yalnızca yetkili hesaplara açıktır. Kayıtlı kuponları görüntüleyebilirsiniz.")
    matches = pd.DataFrame(matches_data)
    team_names = dict(zip(teams.get("id", []), teams.get("name", []))) if not teams.empty else {}
    analyses_by_id = {
        int(record["match_id"]): record
        for record in analyses_data
        if record.get("match_id") is not None
    }
    quote_by_id = {
        int(quote["match_id"]): quote
        for quote in quotes_data or []
        if quote.get("match_id") is not None
    }
    matches_by_id = {
        int(row["id"]): row for row in matches_data if row.get("id") is not None
    }
    upcoming_records: list[dict[str, Any]] = []
    if not matches.empty:
        matches["home_name"] = matches["home_team_id"].map(team_names).fillna("Ev sahibi")
        matches["away_name"] = matches["away_team_id"].map(team_names).fillna("Deplasman")
        matches["kickoff"] = pd.to_datetime(
            matches["match_date"], utc=True, errors="coerce"
        ).dt.tz_convert(ISTANBUL)
        now = pd.Timestamp.now(tz=ISTANBUL)
        status_done = matches["status"].fillna("").astype(str).str.casefold().isin(
            {"live", "finished", *NON_PLAYABLE_MATCH_STATUSES}
        )
        upcoming_records = matches[
            ~status_done
            & matches["kickoff"].notna()
            & (matches["kickoff"] > now)
        ].sort_values("kickoff").to_dict("records")

    c1, c2 = st.columns(2)
    with c1:
        legs = int(
            st.number_input(
                "Her kupondaki maç sayısı", min_value=2, max_value=10, value=2, step=1
            )
        )
    with c2:
        st.caption(
            "Varsayılan 2 maçtır. Her ek maç birleşik olasılığı düşürür. "
            "Yeni kuponlarda Dengeli’nin yaklaşık birleşik olasılığı Karma’dan düşük olamaz. "
            "Tüm oranlar mevcutsa Dengeli’nin toplam oranı Karma’yı aşamaz."
        )

    priced_only = st.checkbox(
        "Yalnızca İddaa oranı bulunan seçimleri kullan",
        value=False,
        help="Her iki kupondaki tüm seçimler için eşleşen bir oran gerekir.",
    )
    minimum_odds = None
    if priced_only:
        minimum_odds = st.number_input(
            "Seçim başına minimum İddaa oranı",
            min_value=1.01, value=1.40, step=0.05, format="%.2f",
            help="Her iki kupondaki her seçime uygulanır. Yeterli seçenek yoksa sınır otomatik düşürülmez.",
        )

    def api_key_setting(name: str) -> str:
        return "".join(get_optional_setting(name).replace("\ufeff", "").split())

    nvidia = nvidia_provider(api_key_setting("NVIDIA_API_KEY"), coupons=True)
    nvidia_only = can_generate_as_user and bool(nvidia["api_key"]) and st.checkbox(
        "Yalnızca NVIDIA NIM kullan",
        help="Kupon seçimlerini yalnızca NVIDIA üretir. Bağlantı hatasında başka sağlayıcı denenmez.",
    )
    home_cover_only = nvidia_only and st.checkbox(
        "Yalnızca 1X (ev sahibi yenilmez)",
        help="Her iki kupon için yalnızca ev sahibi galibiyeti veya beraberlik pazarı kullanılır.",
    )
    preview_1x = home_cover_only and st.checkbox(
        "1X gerekçelerini kaydetmeden önizle",
        help="Önceki maç seçimleri de aday olabilir. Gerekçe geçmişi denetlenir. Kupon kaydedilmez.",
    )
    if nvidia_only:
        st.caption(
            f"NVIDIA her seçimde en az %{NVIDIA_MIN_PROBABILITY * 100:.0f} model olasılığı ve "
            "doğrulanmış maç verisi arar. Lightning seçimleri yapar. Nemotron Super her seçim için "
            "tek yanıtta üç Türkçe gerekçe önerir. İlk önerilerin verileri iki kupon için birlikte planlanır. "
            "İlk önerilerin kaçının geçerli olduğu ve önceki önerilerin neden atlandığı gösterilir. "
            "Takım adı, sayılar ve olasılık ifadelerinin Türkçesi denetlenir. "
            "Kazanan çıktığını ve beraberlik olmadığını aynı cümlede tekrarlayan öneriler elenir. "
            "Tek takımın gol serisine bugünkü rakip eklenmez. Çifte şansta yenilmeme olasılığı da incelenir. "
            "Toplam gol sayısı için önceki anlatımlar denetlenir. Cümle kalıpları ve bitişleri son 100 kayıtlı gerekçeyle karşılaştırılır. "
            "Eksik veya geçersiz yanıt otomatik tamamlanmaz."
        )
    try:
        saved_coupons = load_ai_coupon_runs(selected_day)
    except Exception as exc:
        st.error(
            "Kayıtlı kuponlar okunamadığı için tekrar kontrolü yapılamadı. "
            f"Ayrıntı: {exc}"
        )
        return
    candidate_match_ids = tuple(sorted({int(row["id"]) for row in upcoming_records}))
    try:
        excluded_markets = set() if preview_1x else set(load_ai_coupon_market_keys(candidate_match_ids))
    except Exception as exc:
        st.error(
            "Önceki kuponlardaki maç-pazar seçimleri doğrulanamadı; "
            f"tekrarlı kuponu önlemek için üretim durduruldu. Ayrıntı: {exc}"
        )
        return
    eligible_matches: list[dict[str, Any]] = []
    for row in upcoming_records:
        match_id = int(row["id"])
        cached = _cached_analysis_for_match(analyses_by_id.get(match_id), row)
        if not cached or not str(cached.get("ai_analysis") or "").strip():
            continue
        latest_quote = quote_by_id.get(match_id)
        forecast = cached.get("forecast")
        if not isinstance(forecast, dict) or not isinstance(forecast.get("score_matrix"), list):
            continue
        commentary_odds_current = (
            cached.get("commentary_odds_revision") == iddaa_odds_revision(latest_quote)
        )
        risk_selections = cached.get("ai_risk_selections") if commentary_odds_current else {}
        if not isinstance(risk_selections, dict):
            risk_selections = {}
        home_name, away_name = str(row["home_name"]), str(row["away_name"])
        saved_reasons: dict[str, str] = {}
        for profile in ("low", "medium"):
            profile_selections = risk_selections.get(profile, [])
            if not isinstance(profile_selections, list):
                continue
            for selection in profile_selections:
                if not isinstance(selection, dict):
                    continue
                market = str(selection.get("market", "")).strip()
                try:
                    probability = float(selection["model_probability"])
                except (KeyError, TypeError, ValueError):
                    continue
                if market and 0 < probability < 1:
                    saved_reasons[market] = str(selection.get("reason", ""))[:300]

        # Build a compact, verified market menu from the persisted model forecast.
        # AI commentary remains the reasoning input; cached risk picks are only hints.
        model_markets = _model_markets(forecast, home_name, away_name)
        by_family: dict[str, dict[str, dict[str, Any]]] = {"low": {}, "medium": {}}
        for market, raw_probability in model_markets.items():
            if home_cover_only and market != "1X":
                continue
            try:
                probability = float(raw_probability)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(probability) or not 0.50 <= probability < 1:
                continue
            if nvidia_only and probability < NVIDIA_MIN_PROBABILITY:
                continue
            if coupon_market_key(match_id, market) in excluded_markets:
                continue
            settlement = describe_coupon_market(
                market,
                home_name=home_name,
                away_name=away_name,
                home_team_id=int(row["home_team_id"]),
                away_team_id=int(row["away_team_id"]),
            )
            if settlement is None:
                continue
            price = coupon_selection_odds(latest_quote, settlement)
            if not coupon_price_eligible(price, minimum_odds):
                continue
            family = coupon_market_family(settlement)
            candidate = {
                "match_id": match_id,
                "market": market,
                "market_family": family,
                "probability": probability,
                "iddaa_odds": price,
                "reason": saved_reasons.get(market, ""),
                "settlement": settlement,
                "profiles": [],
            }
            if probability >= 0.60:
                by_family["low"].setdefault(family, {})[market] = candidate
            if 0.50 <= probability <= 0.72:
                by_family["medium"].setdefault(family, {})[market] = candidate

        market_map: dict[str, dict[str, Any]] = {}
        for profile, family_markets in by_family.items():
            for family, candidates in family_markets.items():
                # Keep the market list compact while retaining both variants.
                ranked = _rank_coupon_candidates(list(candidates.values()), "low" if nvidia_only else profile)
                # A mixed-only option just below 55% must not displace the
                # family's best eligible balanced option.
                choices = ranked[:1]
                if profile == "medium" and choices[0]["probability"] < 0.55:
                    choices += [item for item in ranked if item["probability"] >= 0.55][:1]
                if priced_only:
                    # Keep a price alternative alongside the probability-ranked choice.
                    alternative = max(ranked, key=lambda item: item["iddaa_odds"])
                    if alternative not in choices:
                        choices.append(alternative)
                for candidate in choices:
                    candidate_id = (
                        f"{match_id}:"
                        f"{hashlib.sha256(candidate['market'].encode('utf-8')).hexdigest()[:16]}"
                    )
                    existing = market_map.get(candidate_id)
                    if existing is None:
                        candidate = dict(candidate)
                        candidate["candidate_id"] = candidate_id
                        candidate["profiles"] = [profile]
                        market_map[candidate_id] = candidate
                    elif profile not in existing["profiles"]:
                        existing["profiles"].append(profile)

        for candidate in market_map.values():
            candidate["evidence"] = coupon_evidence(row, cached, candidate)
        if nvidia_only:
            market_map = {key: item for key, item in market_map.items() if item["evidence"]}
        if market_map:
            eligible_matches.append(
                {
                    "match_id": match_id,
                    "match": f"{home_name} – {away_name}",
                    "kickoff": row["kickoff"].isoformat(),
                    "commentary": cached["ai_analysis"],
                    "commentary_odds_current": commentary_odds_current,
                    "current_iddaa_quote_available": latest_quote is not None,
                    "odds_captured_at": (latest_quote or {}).get("captured_at"),
                    "markets": list(market_map.values()),
                }
            )

    eligible_matches = eligible_matches[:40]
    if excluded_markets:
        st.caption(
            f"Önceki kuponlarda kullanılmış {len(excluded_markets)} maç-pazar seçimi "
            "yeni kuponlardan çıkarıldı."
        )

    medium_profile_matches, mixed_profile_matches, pair_capacity = coupon_capacity(
        market for match in eligible_matches for market in match["markets"]
    )
    if not upcoming_records:
        st.info("Seçili gün için henüz başlamamış maç bulunmuyor.")
    elif nvidia_only and (medium_profile_matches < legs or pair_capacity < 2 * legs):
        st.warning(
            f"NVIDIA koşullarını sağlayan yeterli seçim yok. Dengeli için {medium_profile_matches}, "
            f"Karma için {mixed_profile_matches} maç uygun. İki kupon için toplam {pair_capacity} "
            "farklı seçim kullanılabilir."
        )
    elif priced_only and (medium_profile_matches < legs or pair_capacity < 2 * legs):
        st.warning(
            f"En az {minimum_odds:.2f} oranla iki kupona yetecek farklı seçim yok. "
            f"Dengeli için {medium_profile_matches}, Karma için {mixed_profile_matches} maç uygun. "
            "Yeni oranlar geldiğinde verileri yenileyin veya minimum oranı değiştirin."
        )
    elif not eligible_matches and not excluded_markets:
        st.info(
            "Yaklaşan maçlar için kullanılabilir AI yorumu ve model tahmini henüz yok. "
            "Analizler hazır olduğunda sayfanın üstünden verileri yenileyin."
        )
    elif medium_profile_matches < legs or pair_capacity < 2 * legs:
        st.warning(
            f"Önceki kuponlarda kullanılan aynı maç-pazar seçimlerini tekrarlamadan "
            f"dengeli ve karma profillerde en az {legs} farklı maç gerekir. "
            f"Şu anda dengeli: {medium_profile_matches}, karma: {mixed_profile_matches}. "
            f"İki kupon için toplam {pair_capacity} farklı seçim kullanılabilir."
        )
    google_api_key = api_key_setting("GOOGLE_API_KEY")
    coupon_models = _coupon_ai_models()
    google_model = coupon_models["Google Gemini"]
    fallback_providers = [
        {
            "provider": "openai_compatible",
            "name": "Groq",
            "api_key": api_key_setting("GROQ_API_KEY"),
            "base_url": "https://api.groq.com/openai/v1",
            "model": coupon_models["Groq"],
            "reasoning_effort": "low",
            "max_output_tokens": 4096,
            "request_timeout_seconds": 45,
        },
        nvidia,
    ]
    if nvidia_only:
        google_api_key = ""
        fallback_providers = [nvidia]
    has_ai_provider = bool(google_api_key) or any(
        provider["api_key"] for provider in fallback_providers
    )
    if not has_ai_provider:
        st.info("AI kupon üretimi için Google, Groq veya NVIDIA API anahtarı ayarlanmalı.")
    can_generate = (
        can_generate_as_user
        and medium_profile_matches >= legs
        and pair_capacity >= 2 * legs
        and has_ai_provider
    )
    generation_signature = hashlib.sha256(
        json.dumps(
            {
                "date": selected_day.isoformat(),
                "legs": legs,
                "coupon_variant_set": ["balanced", "mixed"],
                "market_diversity_version": 34,
                "home_cover_only": home_cover_only,
                "provider": NVIDIA_MODEL if nvidia_only else "auto",
                "priced_only": priced_only,
                "minimum_odds": minimum_odds,
                "excluded_markets": sorted(excluded_markets),
                "matches": [
                    {
                        "match_id": match["match_id"],
                        "commentary": match["commentary"],
                        "commentary_odds_current": match["commentary_odds_current"],
                        "current_iddaa_quote_available": match[
                            "current_iddaa_quote_available"
                        ],
                        "markets": [
                            (item["candidate_id"], item["probability"], item["iddaa_odds"], item["evidence"])
                            for item in match["markets"]
                        ],
                    }
                    for match in eligible_matches
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if st.button(
        "1X önizlemesi oluştur" if preview_1x else "✨ Yapay zekâ ile 2 kupon oluştur",
        type="primary",
        disabled=not can_generate,
        width="stretch",
    ):
        with st.spinner("Mevcut maç yorumları değerlendiriliyor; yeni maç yorumu üretilmiyor…"):
            try:
                learning = [
                    row
                    for row in load_ai_coupon_learning_summary()
                    if int(row.get("settled_count") or 0)
                    >= 10
                ]
                generated_request = st.session_state.get("ai_coupon_generated_request")
                if (
                    not preview_1x and isinstance(generated_request, dict)
                    and generated_request.get("signature") == generation_signature
                ):
                    variants = generated_request["variants"]
                else:
                    variants = generate_ai_coupon_variants(
                        {
                            "coupon_date": selected_day.isoformat(),
                            "requested_legs": legs,
                            "minimum_odds": minimum_odds,
                            "matches": eligible_matches,
                            "historical_performance": learning,
                            "excluded_markets": sorted(excluded_markets),
                        },
                        api_key=google_api_key,
                        model=google_model,
                        fallback_providers=fallback_providers,
                        reason_history=lambda: load_recent_coupon_reasons(team_names),
                    )
                    if preview_1x:
                        picks = [pick for variant in variants for pick in variant["picks"]]
                        passed = sum(pick.get("nvidia_first_valid") is True for pick in picks)
                        st.info(f"1X önizlemesi · İlk öneriler {passed}/{len(picks)} geçerli · Kayıt yapılmadı.")
                        for pick in picks:
                            st.text(f"{pick['match']} · {pick['market']} · {pick.get('nvidia_reason_rank')}. öneri · {pick['ai_reason']}")
                            if pick.get("nvidia_first_issue"):
                                st.caption(pick["nvidia_first_issue"])
                        return
                    st.session_state["ai_coupon_generated_request"] = {
                        "signature": generation_signature,
                        "variants": variants,
                    }
                session_id = st.session_state.setdefault(
                    "ai_coupon_session_id", str(uuid4())
                )
                pending_request = st.session_state.get("ai_coupon_pending_request")
                if (
                    not isinstance(pending_request, dict)
                    or pending_request.get("signature") != generation_signature
                ):
                    pending_request = {
                        "signature": generation_signature,
                        "request_id": str(uuid4()),
                    }
                    st.session_state["ai_coupon_pending_request"] = pending_request
                coupons_to_save = [
                    {
                        "variant": variant["variant"],
                        "picks": [
                            {
                                "candidate_id": pick["candidate_id"],
                                "match_id": pick["match_id"],
                                "market": pick["market"],
                                "market_family": pick["market_family"],
                                "probability": pick["probability"],
                                "source_reason": pick["reason"],
                                "reason": pick["ai_reason"],
                                "settlement": pick["settlement"],
                            }
                            for pick in variant["picks"]
                        ],
                    }
                    for variant in variants
                ]
                submit_ai_coupon_runs(
                    request_id=pending_request["request_id"],
                    session_id=session_id,
                    coupon_date=selected_day,
                    ai_model=str(variants[0].get("ai_model", google_model)),
                    coupons=coupons_to_save,
                )
                st.session_state.pop("ai_coupon_pending_request", None)
                st.session_state.pop("ai_coupon_generated_request", None)
                st.session_state["ai_coupon_saved_day"] = selected_day
                st.session_state["ai_coupon_saved_nvidia"] = str(
                    variants[0].get("ai_model", "")
                ).startswith("NVIDIA NIM:")
                st.session_state["ai_coupon_writer_stats"] = [
                    (pick.get("nvidia_read_retries", 0), pick.get("nvidia_writer_seconds", 0))
                    for variant in variants for pick in variant["picks"]
                ]
                st.session_state["ai_coupon_reason_ranks"] = [
                    pick.get("nvidia_reason_rank") for variant in variants for pick in variant["picks"]
                ]
                st.session_state["ai_coupon_first_valid"] = sum(
                    pick.get("nvidia_first_valid") is True for variant in variants for pick in variant["picks"]
                )
                st.session_state["ai_coupon_skipped"] = [
                    (pick["match"], pick["market"], pick["nvidia_reason_rank"], pick["nvidia_skipped"])
                    for variant in variants for pick in variant["picks"] if pick.get("nvidia_skipped")
                ]
                st.rerun()
            except Exception as exc:
                st.error(f"AI kuponu oluşturulamadı veya kaydedilemedi: {exc}")

    if st.session_state.pop("ai_coupon_saved_day", None) == selected_day:
        st.success("Dengeli ve Karma kuponlar kaydedildi.")
        ranks = st.session_state.pop("ai_coupon_reason_ranks", [])
        first_valid = st.session_state.pop("ai_coupon_first_valid", None)
        skipped = st.session_state.pop("ai_coupon_skipped", [])
        stats = st.session_state.pop("ai_coupon_writer_stats", [])
        if st.session_state.pop("ai_coupon_saved_nvidia", False):
            st.caption("NVIDIA’nın ilk seçim yanıtı doğrulandı. Düzeltme isteği gönderilmedi. "
                       "Nemotron Super her seçimin gerekçesini ayrı yazdı.")
            if stats:
                st.caption(f"Zaman aşımı nedeniyle yinelenen gerekçe isteği sayısı {sum(r for r, _ in stats)}. "
                           f"En uzun gerekçe süresi {max(s for _, s in stats):.1f} saniye.")
            if ranks and all(rank in (1, 2, 3) for rank in ranks):
                if first_valid is not None:
                    st.caption(f"İlk gerekçe önerilerinin {first_valid}/{len(ranks)} tanesi tek başına doğrulamadan geçti.")
                st.caption(
                    f"İlk yanıttaki üç öneriden {ranks.count(1)} seçimde birinci, "
                    f"{ranks.count(2)} seçimde ikinci, {ranks.count(3)} seçimde üçüncü cümle kaydedildi."
                )
                for match, market, rank, explanations in skipped:
                    details = " ".join(f"{n}. öneri — {why}" for n, why in enumerate(explanations, 1))
                    st.caption(f"{match} · {market} · {rank}. öneri kaydedildi. {details}")
    if can_generate_as_user and nvidia["api_key"]:
        with st.expander("Yedek sağlayıcı kontrolü"):
            st.caption("NVIDIA iki örnek maçla sınanır. Kupon kaydedilmez.")
            if st.button("NVIDIA bağlantısını test et"):
                try:
                    with st.spinner("NVIDIA yanıtı bekleniyor…"):
                        count = check_nvidia_coupons(nvidia)
                except MatchAnalysisAIError as exc:
                    st.error(str(exc))
                else:
                    message = f"{NVIDIA_MODEL} yanıt verdi. Model {count}/4 seçimi doğrudan üretti."
                    if count == 4:
                        st.success(message)
                    else:
                        st.warning(message)

    st.markdown("### Kaydedilen kuponlar")
    if not saved_coupons:
        st.info(f"{selected_day:%d.%m.%Y} için kaydedilmiş kupon yok.")
        return

    variant_labels = {
        "low_risk": "Temkinli (önceki kupon)",
        "balanced": "Dengeli",
        "mixed": "Karma",
    }
    status_labels = {
        "pending": "Maçlar bekleniyor",
        "won": "Kupon tuttu",
        "lost": "Kupon tutmadı",
        "void": "Kupon geçersiz",
    }
    cards = st.columns(2)
    for index, coupon in enumerate(saved_coupons):
        with cards[index % 2]:
            with st.container(border=True):
                st.markdown(f"#### {variant_labels.get(coupon['variant'], coupon['variant'])}")
                created_at = pd.to_datetime(coupon["created_at"], utc=True).tz_convert(ISTANBUL)
                st.caption(
                    f"{created_at:%d.%m.%Y %H:%M} · "
                    f"{status_labels.get(coupon['status'], coupon['status'])}"
                )
                selections = coupon.get("selections", [])
                if coupon.get("ai_model") and selections:
                    filled = sum(
                        str(item.get("ai_reason") or "").startswith(AUTO_COMPLETION_REASON)
                        for item in selections
                    )
                    st.caption(f"{coupon['ai_model']} · Otomatik tamamlama {filled}/{len(selections)}")
                probabilities = [float(item["model_probability"]) for item in selections]
                if probabilities:
                    st.metric("Seçim sayısı", len(selections))
                    st.caption(
                        "Ortalama model olasılığı: "
                        f"%{sum(probabilities) / len(probabilities) * 100:.1f}"
                    )
                    st.metric(
                        "Yaklaşık birleşik olasılık",
                        f"%{math.prod(probabilities) * 100:.1f}",
                        help=(
                            "Seçimlerin bağımsız olduğu varsayımıyla model olasılıklarının "
                            "çarpımıdır; kesin sonuç veya kazanç oranı değildir."
                        ),
                    )
                prices = _render_coupon_odds(selections)
                for item, selection_odds in zip(selections, prices):
                    match = matches_by_id.get(int(item["match_id"]), {})
                    home = team_names.get(int(match.get("home_team_id", -1)), "Ev sahibi")
                    away = team_names.get(int(match.get("away_team_id", -1)), "Deplasman")
                    st.markdown(f"**{home} – {away}**")
                    st.write(str(item.get("market", "")))
                    st.caption(
                        f"Kupon oluşturulurken kayıtlı oran: {selection_odds:.2f}"
                        if selection_odds is not None
                        else "Kupon oluşturulduğu ana ait oran bulunamadı"
                    )
                    selection_status = item.get("status", "pending")
                    selection_label = {
                        "pending": "Bekliyor",
                        "won": "Tuttu",
                        "lost": "Tutmadı",
                        "void": "Geçersiz",
                    }.get(selection_status, selection_status)
                    st.caption(
                        f"Model: %{float(item['model_probability']) * 100:.1f} · "
                        f"{selection_label}"
                    )
                    if item.get("ai_reason"):
                        _render_coupon_reason(
                            coupon_reason(str(item["ai_reason"]), float(item["model_probability"]))
                        )
                    kickoff = pd.to_datetime(
                        match.get("match_date"), utc=True, errors="coerce"
                    )
                    if not pd.isna(kickoff):
                        st.caption(f"Başlama: {kickoff.tz_convert(ISTANBUL):%H:%M}")
                    st.divider()
    st.caption(
        "Birleşik kupon olasılığı maçların bağımsız olduğunu varsayarak yaklaşık hesaplanır; "
        "kupon tutma veya bahis kazancı garantisi değildir. Sonuçlar maç skorları kesinleşince otomatik güncellenir."
    )


def _render_coupon_reason(reason: str) -> None:
    """Display AI generated reason text without parsing Markdown or links."""
    st.text(reason)


def render_coupon_results(teams: pd.DataFrame) -> None:
    """Show saved AI coupon outcomes across a selectable date range."""
    st.markdown(
        "<section class='hero'><div class='hero-kicker'>Kupon geçmişi ve sonuçlar</div>"
        "<h1>Kupon Sonuçları</h1><p>Maçlar tamamlandıkça kupon ve seçim sonuçları otomatik güncellenir.</p></section>",
        unsafe_allow_html=True,
    )
    today = datetime.now(ISTANBUL).date()
    default_start = date.fromordinal(max(date.min.toordinal(), today.toordinal() - 29))
    selected_range = st.date_input(
        "Kupon tarih aralığı",
        value=(default_start, today),
        format="DD.MM.YYYY",
        key="coupon_results_date_range",
    )
    if not isinstance(selected_range, (tuple, list)) or len(selected_range) != 2:
        st.info("Sonuçları görmek için başlangıç ve bitiş tarihlerini seçin.")
        return
    start_date, end_date = selected_range
    if not isinstance(start_date, date) or not isinstance(end_date, date):
        st.info("Geçerli bir tarih aralığı seçin.")
        return

    try:
        coupons = load_ai_coupon_history(start_date, end_date)
    except Exception as exc:
        st.error(f"Kupon sonuçları yüklenemedi: {exc}")
        return

    labels = {
        "pending": "Bekliyor",
        "won": "Tuttu",
        "lost": "Tutmadı",
        "void": "Geçersiz",
    }
    variants = {
        "low_risk": "Temkinli (önceki kupon)",
        "balanced": "Dengeli",
        "mixed": "Karma",
    }
    counts = {
        status: sum(coupon.get("status") == status for coupon in coupons)
        for status in ("won", "lost", "pending", "void")
    }
    metrics = st.columns(5)
    metrics[0].metric("Toplam kupon", len(coupons))
    metrics[1].metric("Tuttu", counts["won"])
    metrics[2].metric("Tutmadı", counts["lost"])
    metrics[3].metric("Bekliyor", counts["pending"])
    metrics[4].metric("Geçersiz", counts["void"])

    settled_count = counts["won"] + counts["lost"]
    if settled_count:
        st.caption(
            f"Sonuçlanan kuponlarda tutma oranı: %{counts['won'] / settled_count * 100:.1f} "
            f"({counts['won']} / {settled_count}). Geçersiz kuponlar bu orana dahil değildir."
        )

    status_filter = st.selectbox(
        "Sonuç durumu",
        options=["Tümü", "Bekliyor", "Tuttu", "Tutmadı", "Geçersiz"],
        key="coupon_results_status_filter",
    )
    status_codes = {
        "Bekliyor": "pending",
        "Tuttu": "won",
        "Tutmadı": "lost",
        "Geçersiz": "void",
    }
    visible_coupons = [
        coupon
        for coupon in coupons
        if status_filter == "Tümü" or coupon.get("status") == status_codes[status_filter]
    ]
    if not visible_coupons:
        st.info("Bu tarih aralığı ve sonuç filtresinde kupon bulunamadı.")
        return

    team_names: dict[int, str] = {}
    if not teams.empty and {"id", "name"}.issubset(teams.columns):
        team_names = {
            int(row.id): str(row.name)
            for row in teams[["id", "name"]].itertuples(index=False)
            if pd.notna(row.id)
        }

    for offset in range(0, len(visible_coupons), 2):
        columns = st.columns(2)
        for column, coupon in zip(columns, visible_coupons[offset : offset + 2]):
            with column:
                with st.container(border=True):
                    status = str(coupon.get("status") or "pending")
                    st.markdown(
                        f"#### {variants.get(coupon.get('variant'), coupon.get('variant', 'Kupon'))}"
                    )
                    st.caption(
                        f"{pd.to_datetime(coupon.get('coupon_date'), errors='coerce'):%d.%m.%Y} · "
                        f"{labels.get(status, status)}"
                    )
                    selections = coupon.get("selections", [])
                    prices = _render_coupon_odds(selections)
                    for selection, selection_odds in zip(selections, prices):
                        match = selection.get("match") or {}
                        try:
                            home_id = int(match.get("home_team_id"))
                            away_id = int(match.get("away_team_id"))
                        except (TypeError, ValueError):
                            home_id = away_id = -1
                        home = team_names.get(home_id, "Ev sahibi")
                        away = team_names.get(away_id, "Deplasman")
                        st.markdown(f"**{home} – {away}**")
                        st.write(str(selection.get("market") or "Seçim bilgisi yok"))
                        st.caption(
                            f"Kupon oluşturulurken kayıtlı oran: {selection_odds:.2f}"
                            if selection_odds is not None
                            else "Kupon oluşturulduğu ana ait oran bulunamadı"
                        )
                        match_status = str(match.get("status") or "").casefold()
                        if match.get("home_score") is not None and match.get("away_score") is not None:
                            st.caption(
                                f"Skor: {match['home_score']}–{match['away_score']} · "
                                f"Seçim: {labels.get(selection.get('status'), selection.get('status', 'Bekliyor'))}"
                            )
                        elif match_status in {"cancelled", "postponed", "abandoned", "walkover"}:
                            st.caption(f"Maç iptal edildi/ertelendi · Seçim: {labels.get(selection.get('status'), 'Geçersiz')}")
                        else:
                            st.caption(
                                f"Maç sonucu bekleniyor · Seçim: "
                                f"{labels.get(selection.get('status'), 'Bekliyor')}"
                            )
                        probability = selection.get("model_probability")
                        if probability is not None:
                            st.caption(f"Model olasılığı: %{float(probability) * 100:.1f}")
                        st.divider()

    st.caption(
        "Kupon durumu, seçimlerin resmi maç skorlarına göre belirlenir. Tutma oranı yalnızca "
        "sonuçlanan ve geçersiz olmayan kuponlar üzerinden hesaplanır; geçmiş sonuçlar gelecek performansı garanti etmez."
    )






if __name__ == '__main__':
    render_auth_sidebar()
    st.markdown("<section class='hero'><div class='hero-kicker'>Günlük karşılaşmalar · iddaa marketleri</div><h1>Maç Merkezi</h1><p>Maçları inceleyin, marketleri karşılaştırın ve maç istatistikleri arşivine ulaşın.</p></section>", unsafe_allow_html=True)
    today = datetime.now(ISTANBUL).date()
    # Keep a user's manually selected day during normal reruns, but advance it
    # automatically after midnight so yesterday's finished fixtures do not
    # make today's page appear empty.
    if st.session_state.get("_match_day_session_date") != today:
        st.session_state["match_day_picker"] = today
        st.session_state["_match_day_session_date"] = today
    col, refresh_col, _ = st.columns([1, 1, 2])
    with col:
        selected_day = st.date_input(
            "Maç günü", format="DD.MM.YYYY", key="match_day_picker"
        )
    with refresh_col:
        st.write("")
        if st.button("Verileri şimdi yenile", width="stretch"):
            get_db.clear()
            load_reference_catalog.clear()
            load_match_day.clear()
            count_completed_match_history.clear()
            load_completed_match_history.clear()
            load_evaluated_prediction_filter_options.clear()
            load_evaluated_prediction_results.clear()
            load_forecast_evaluation_results.clear()
            load_iddaa_market_history.clear()
            load_snapshot_prices.clear()
            load_ai_coupon_runs.clear()
            load_ai_coupon_market_keys.clear()
            load_ai_coupon_learning_summary.clear()
            load_ai_coupon_history.clear()
            load_league_match_history.clear()
            load_recent_team_matches.clear()
            load_fixture_lineups_for_matches.clear()
            load_previous_team_match_history.clear()
            load_match_statistics_check_times.clear()
            load_iddaa_market_labels.clear()
            st.rerun()
    try:
        teams, leagues = load_reference_catalog()
    except Exception as exc:
        st.error(f"Takım ve lig bilgileri yüklenemedi: {exc}")
        teams, leagues = pd.DataFrame(), pd.DataFrame()
    section = st.radio(
        "Bölüm",
        [
            "⚽  Maç Analizleri",
            "🎟️  Kupon Oluşturucu",
            "🏁  Kupon Sonuçları",
            "📊  İstatistik Arşivi",
            "📈  Tahmin Performansı",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )
    if section == "⚽  Maç Analizleri":
        try:
            match_records, quote_records, analyses = load_match_day(selected_day)
            render_analysis(
                match_records, quote_records, analyses, teams, leagues, selected_day
            )
        except Exception as exc:
            st.error(f"Maç ve oran verileri yüklenemedi: {exc}")
    elif section == "🎟️  Kupon Oluşturucu":
        try:
            match_records, quote_records, analyses = load_match_day(selected_day)
            render_auto_coupon(
                match_records, analyses, teams, selected_day, quotes_data=quote_records
            )
        except Exception as exc:
            st.error(f"Otomatik kupon verileri hazırlanamadı: {exc}")
    elif section == "🏁  Kupon Sonuçları":
        render_coupon_results(teams)
    elif section == "📊  İstatistik Arşivi":
        render_archive()
    else:
        render_performance()
