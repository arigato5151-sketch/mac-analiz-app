"""Translate supported AI coupon markets into deterministic match outcomes."""

from __future__ import annotations

import math
import json
import re
import unicodedata
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any

from app.market_mapping import full_time_market, standard_market_price


_TOTAL_MARKET = re.compile(r"^(\d+(?:,\d+)?) gol (üst|alt)$", re.IGNORECASE)
_EXACT_SCORE = re.compile(r"^Tam skor (\d+)[–-](\d+)$", re.IGNORECASE)
_TEAM_TOTAL = re.compile(r"^(.+?) (0,5|1,5|2,5) gol (üst|alt)$", re.IGNORECASE)


def _coupon_market_lower(value: str) -> str:
    """Match SQL coupon normalization, independent of Turkish I collation rules."""
    return value.translate(str.maketrans({"I": "i", "İ": "i", "ı": "i"})).lower()


_BTTS_OUTCOMES = {
    _coupon_market_lower(f"Karşılıklı gol{separator}{label}"): outcome
    for separator in (" · ", " ")
    for label, outcome in (("Var", "yes"), ("Yok", "no"))
}


def describe_coupon_market(
    market: str, *, home_name: str, away_name: str, home_team_id: int, away_team_id: int
) -> dict[str, Any] | None:
    """Return a machine-readable settlement rule for a known model market."""
    label = market.strip()
    normalized = _coupon_market_lower(label)
    if normalized in {"1x", "x2", "12"}:
        return {"kind": "double_chance", "outcome": normalized.upper()}
    if normalized == "beraberlik":
        return {"kind": "result", "outcome": "draw"}
    if normalized.startswith("maç sonucu 1 · "):
        return {"kind": "result", "outcome": "home"}
    if normalized.startswith("maç sonucu 2 · "):
        return {"kind": "result", "outcome": "away"}
    if normalized in _BTTS_OUTCOMES:
        return {"kind": "btts", "outcome": _BTTS_OUTCOMES[normalized]}

    exact_score = _EXACT_SCORE.fullmatch(label)
    if exact_score:
        return {
            "kind": "exact_score",
            "home_score": int(exact_score.group(1)),
            "away_score": int(exact_score.group(2)),
        }

    total_market = _TOTAL_MARKET.fullmatch(label)
    if total_market:
        return {
            "kind": "total_goals",
            "line": float(total_market.group(1).replace(",", ".")),
            "outcome": _coupon_market_lower(total_market.group(2)),
        }

    team_total = _TEAM_TOTAL.fullmatch(label)
    if team_total:
        team_name = _coupon_market_lower(team_total.group(1))
        if team_name == _coupon_market_lower(home_name):
            side = "home"
        elif team_name == _coupon_market_lower(away_name):
            side = "away"
        else:
            return None
        return {
            "kind": "team_goals",
            "side": side,
            "team_id": int(home_team_id if side == "home" else away_team_id),
            "line": float(team_total.group(2).replace(",", ".")),
            "outcome": _coupon_market_lower(team_total.group(3)),
        }

    if normalized == _coupon_market_lower(f"{home_name} kazanır ve kg yok"):
        return {"kind": "combined", "outcome": "home_win_away_zero"}
    if normalized == _coupon_market_lower(f"{away_name} kazanır ve kg yok"):
        return {"kind": "combined", "outcome": "away_win_home_zero"}
    if normalized == _coupon_market_lower(f"{home_name} kazanır ve 2,5 üst"):
        return {"kind": "combined", "outcome": "home_win_over_2_5"}
    if normalized == _coupon_market_lower(f"{away_name} kazanır ve 2,5 üst"):
        return {"kind": "combined", "outcome": "away_win_over_2_5"}
    return None


def coupon_market_family(settlement: dict[str, Any]) -> str:
    """Group a settlement rule into a stable, coarse learning category."""
    return {
        "double_chance": "double_chance",
        "result": "match_result",
        "total_goals": "total_goals",
        "team_goals": "team_goals",
        "btts": "btts",
        "combined": "combined",
        "exact_score": "score",
    }.get(str(settlement.get("kind")), "other")


def settle_coupon_selection(
    selection: dict[str, Any], match: dict[str, Any]
) -> str | None:
    """Settle one selection as won/lost; return None until a final score exists."""
    if str(match.get("status") or "").casefold() in {"cancelled", "postponed", "abandoned", "walkover"}:
        return "void"
    if str(match.get("status") or "").casefold() != "finished":
        return None
    try:
        home_score = int(match["home_score"])
        away_score = int(match["away_score"])
    except (KeyError, TypeError, ValueError):
        return None
    if home_score < 0 or away_score < 0:
        return None

    settlement = selection.get("settlement")
    if not isinstance(settlement, dict):
        return "void"
    kind = settlement.get("kind")
    outcome = settlement.get("outcome")
    if kind == "result":
        actual = "home" if home_score > away_score else "away" if away_score > home_score else "draw"
        won = actual == outcome
    elif kind == "double_chance":
        actual = "1" if home_score > away_score else "2" if away_score > home_score else "X"
        won = {"1X": actual in {"1", "X"}, "X2": actual in {"X", "2"}, "12": actual in {"1", "2"}}.get(
            str(outcome), False
        )
    elif kind == "btts":
        both_scored = home_score > 0 and away_score > 0
        won = both_scored if outcome == "yes" else not both_scored if outcome == "no" else False
    elif kind in {"total_goals", "team_goals"}:
        try:
            line = float(settlement["line"])
        except (KeyError, TypeError, ValueError):
            return "void"
        goals = (
            home_score + away_score
            if kind == "total_goals"
            else home_score if settlement.get("side") == "home"
            else away_score if settlement.get("side") == "away"
            else None
        )
        if goals is None or not math.isfinite(line):
            return "void"
        won = goals > line if outcome == "üst" else goals < line if outcome == "alt" else False
    elif kind == "exact_score":
        won = home_score == settlement.get("home_score") and away_score == settlement.get("away_score")
    elif kind == "combined":
        combined_checks = {
            "home_win_away_zero": home_score > away_score and away_score == 0,
            "away_win_home_zero": away_score > home_score and home_score == 0,
            "home_win_over_2_5": home_score > away_score and home_score + away_score >= 3,
            "away_win_over_2_5": away_score > home_score and home_score + away_score >= 3,
        }
        won = combined_checks.get(str(outcome), False)
    else:
        return "void"
    return "won" if won else "lost"


def settled_coupon_status(selection_statuses: list[str]) -> str:
    """Return accumulator status, treating void legs as removed selections."""
    if any(status == "lost" for status in selection_statuses):
        return "lost"
    if not selection_statuses or any(status == "pending" for status in selection_statuses):
        return "pending"
    if any(status == "won" for status in selection_statuses):
        return "won"
    return "void"


def coupon_total_odds(prices: Iterable[Any]) -> Decimal | None:
    """Multiply all quoted decimal prices. Never display a partial total."""
    with localcontext() as context:
        context.prec = 60
        total = Decimal(1)
        for price in prices:
            try:
                value = Decimal(str(price))
            except InvalidOperation:
                return None
            if not value.is_finite() or value <= 1:
                return None
            total *= value
        return total if total > 1 else None


def coupon_selection_odds(
    quote: dict[str, Any] | None, settlement: dict[str, Any] | None
) -> float | None:
    """Find the latest stored IdDaa price corresponding to a coupon selection."""
    if not isinstance(quote, dict) or not isinstance(settlement, dict):
        return None
    payload = quote.get("odds")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return None
    if not isinstance(payload, dict) or payload.get("source") != "iddaa.com":
        return None

    def normalize(value: object) -> str:
        decomposed = unicodedata.normalize("NFKD", str(value or "").casefold())
        return "".join(char for char in decomposed if not unicodedata.combining(char))

    def parse_line(value: object) -> float | None:
        try:
            return float(str(value).replace(",", "."))
        except (TypeError, ValueError):
            return None

    kind = str(settlement.get("kind") or "")
    outcome = normalize(settlement.get("outcome"))
    target_line = parse_line(settlement.get("line"))
    for market in payload.get("markets", []):
        if not isinstance(market, dict):
            continue
        category = full_time_market(market)
        selections = market.get("selections", [])
        if not isinstance(selections, list):
            continue
        if kind == "team_goals":
            side = settlement.get("side")
            if side not in ("home", "away") or category != f"{side}_goals":
                continue
        elif category != kind:
            continue
        if kind in {"total_goals", "team_goals"}:
            if target_line is None or parse_line(market.get("line")) != target_line:
                continue
            expected_names = {"ust", "over"} if outcome == "ust" else {"alt", "under"}
        elif kind == "result":
            expected_names = {"home": {"1"}, "away": {"2"}, "draw": {"x", "0"}}.get(outcome, set())
        elif kind == "double_chance":
            expected_names = {
                "1x": {"1x", "1 ve 0", "0 ve 1"},
                "x2": {"x2", "0 ve 2", "2 ve 0"},
                "12": {"12", "1 ve 2", "2 ve 1"},
            }.get(outcome, set())
        elif kind == "btts":
            expected_names = {"var", "evet", "yes"} if outcome == "yes" else {"yok", "hayir", "no"}
        else:
            return None

        for selection in selections:
            if not isinstance(selection, dict):
                continue
            name = normalize(selection.get("name") or selection.get("id"))
            if name not in expected_names:
                continue
            try:
                odds = standard_market_price(selection)
            except (TypeError, ValueError):
                continue
            if math.isfinite(odds) and odds > 1:
                return odds
    return None
