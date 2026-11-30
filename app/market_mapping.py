"""Helpers for mapping individual bookmaker selections to model outcomes."""

from __future__ import annotations

import unicodedata
import math
from typing import Any


def is_compound_selection(label: str) -> bool:
    """Prevent combo selections from being treated as a single market outcome."""
    normalized = unicodedata.normalize("NFKD", label.casefold())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    compact = "".join(char for char in normalized if char.isalnum())
    if compact in {"1ve0", "0ve1", "0ve2", "2ve0", "1ve2", "2ve1"}:
        return False
    return " ve " in f" {normalized.strip()} " or " and " in f" {normalized.strip()} "


def total_goals_outcome(label: str) -> str | None:
    """Map only a standalone Over/Under selection, never a combo containing it."""
    normalized = unicodedata.normalize("NFKD", label.casefold())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    normalized = " ".join(normalized.split())
    return {"ust": "over", "over": "over", "alt": "under", "under": "under"}.get(normalized)


def standard_market_price(selection: dict[str, Any]) -> float:
    """Use IdDaa's standard odd; wodd is a separate promotional price field."""
    value = selection.get("odds")
    if value is None:
        value = selection.get("display_odds")
    return float(value)


def iddaa_fair_probabilities(payload: Any) -> dict[str, list[float]]:
    """Extract de-vig full-time 1X2, O/U 2.5 and BTTS probabilities."""
    if not isinstance(payload, dict) or not isinstance(payload.get("markets"), list):
        return {}
    groups: dict[str, dict[str, float]] = {}
    for market in payload["markets"]:
        if not isinstance(market, dict) or not isinstance(market.get("selections"), list):
            continue
        name = _normalize_label(market.get("market_name"))
        line = str(market.get("line") or "").replace(",", ".")
        selections: dict[str, float] = {}
        for selection in market["selections"]:
            if not isinstance(selection, dict):
                continue
            label = _normalize_label(selection.get("name") or selection.get("id"))
            try:
                odd = float(selection.get("odds", selection.get("display_odds")))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(odd) or odd <= 1:
                continue
            if label in {"1", "1.", "ev sahibi", "ev sahibi kazanir"}:
                outcome = "home"
            elif label in {"x", "0", "beraberlik"}:
                outcome = "draw"
            elif label in {"2", "2.", "deplasman", "deplasman kazanir"}:
                outcome = "away"
            elif label in {"ust", "over"}:
                outcome = "over"
            elif label in {"alt", "under"}:
                outcome = "under"
            elif label in {"var", "evet", "yes"}:
                outcome = "yes"
            elif label in {"yok", "hayir", "no"}:
                outcome = "no"
            else:
                continue
            selections[outcome] = 1 / odd
        is_full_match = not any(token in name for token in ("ilk yari", "1. yari", "first half", "half time"))
        is_match_result = is_full_match and any(token in name for token in ("mac sonucu", "match result", "1x2"))
        is_match_total = is_full_match and any(
            token in name for token in ("mac sonucu", "toplam gol", "total goals", "goal total")
        ) and not any(token in name for token in ("ev sahibi", "deplasman", "home team", "away team", "korner", "corner"))
        if is_match_result and {"home", "draw", "away"}.issubset(selections):
            groups["1X2"] = {key: selections[key] for key in ("home", "draw", "away")}
        elif {"over", "under"}.issubset(selections) and (
            is_match_total and (line in {"2.5", "2.50"} or "2.5" in name)
        ):
            groups["Toplam gol 2,5 üst"] = {key: selections[key] for key in ("over", "under")}
        elif {"yes", "no"}.issubset(selections) and any(token in name for token in ("karsilikli", "kg", "both teams")):
            groups["Karşılıklı gol (KG Var)"] = {key: selections[key] for key in ("yes", "no")}
    normalized: dict[str, list[float]] = {}
    for market, values in groups.items():
        total = sum(values.values())
        if total > 0 and math.isfinite(total):
            normalized[market] = [value / total for value in values.values()]
    return normalized


def _normalize_label(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    return "".join(char for char in text if not unicodedata.combining(char)).replace("ı", "i")
