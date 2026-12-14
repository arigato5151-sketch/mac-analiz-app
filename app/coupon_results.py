"""Translate supported AI coupon markets into deterministic match outcomes."""

from __future__ import annotations

import math
import json
import re
import unicodedata
from typing import Any


_TOTAL_MARKET = re.compile(r"^(\d+(?:,\d+)?) gol (üst|alt)$", re.IGNORECASE)
_EXACT_SCORE = re.compile(r"^Tam skor (\d+)[–-](\d+)$", re.IGNORECASE)
_TEAM_TOTAL = re.compile(r"^(.+?) (0,5|1,5|2,5) gol (üst|alt)$", re.IGNORECASE)


def _coupon_market_lower(value: str) -> str:
    """Match SQL coupon normalization, independent of Turkish I collation rules."""
    return value.translate(str.maketrans({"I": "i", "İ": "i", "ı": "i"})).lower()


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
    if normalized == "karşılıklı gol · var":
        return {"kind": "btts", "outcome": "yes"}
    if normalized == "karşılıklı gol · yok":
        return {"kind": "btts", "outcome": "no"}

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

    if normalized == f"{_coupon_market_lower(home_name)} kazanır ve kg yok":
        return {"kind": "combined", "outcome": "home_win_away_zero"}
    if normalized == f"{_coupon_market_lower(away_name)} kazanır ve kg yok":
        return {"kind": "combined", "outcome": "away_win_home_zero"}
    if normalized == f"{_coupon_market_lower(home_name)} kazanır ve 2,5 üst":
        return {"kind": "combined", "outcome": "home_win_over_2_5"}
    if normalized == f"{_coupon_market_lower(away_name)} kazanır ve 2,5 üst":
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
        market_name = normalize(market.get("market_name"))
        selections = market.get("selections", [])
        if not isinstance(selections, list):
            continue
        names = {normalize(item.get("name") or item.get("id")) for item in selections if isinstance(item, dict)}

        expected_names: set[str]
        if kind == "result":
            if not ("mac sonucu" in market_name or names in ({"1", "x", "2"}, {"1", "0", "2"})):
                continue
            expected_names = {"1"} if outcome == "home" else {"2"} if outcome == "away" else {"x", "0"}
        elif kind == "double_chance":
            expected_names = {outcome}
            if outcome not in names:
                continue
        elif kind == "total_goals":
            market_line = parse_line(market.get("line"))
            if target_line is not None and market_line is not None and market_line != target_line:
                continue
            if not ("alt" in names and "ust" in names) and not any(term in market_name for term in ("alt/ust", "alt ust", "over/under")):
                continue
            expected_names = {"ust", "over"} if outcome == "ust" else {"alt", "under"}
        elif kind == "btts":
            if "karsilikli gol" not in market_name and not names.intersection({"var", "yok", "evet", "hayir", "yes", "no"}):
                continue
            expected_names = {"var", "evet", "yes"} if outcome == "yes" else {"yok", "hayir", "no"}
        elif kind == "team_goals":
            try:
                market_id = str(market.get("market_id"))
                side = str(settlement.get("side"))
            except (TypeError, ValueError):
                continue
            if market_id not in ({"603"} if side == "home" else {"604"}):
                continue
            market_line = parse_line(market.get("line"))
            if target_line is not None and market_line is not None and market_line != target_line:
                continue
            expected_names = {"ust", "over"} if outcome == "ust" else {"alt", "under"}
        else:
            return None

        for selection in selections:
            if not isinstance(selection, dict):
                continue
            name = normalize(selection.get("name") or selection.get("id"))
            if name not in expected_names:
                continue
            try:
                odds = float(selection.get("odds") or selection.get("display_odds"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(odds) and odds > 1:
                return odds
    return None
