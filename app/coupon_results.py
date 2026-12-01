"""Translate supported AI coupon markets into deterministic match outcomes."""

from __future__ import annotations

import math
import re
from typing import Any


_TOTAL_MARKET = re.compile(r"^(\d+(?:,\d+)?) gol (üst|alt)$", re.IGNORECASE)
_EXACT_SCORE = re.compile(r"^Tam skor (\d+)[–-](\d+)$", re.IGNORECASE)
_TEAM_TOTAL = re.compile(r"^(.+?) (0,5|1,5|2,5) gol (üst|alt)$", re.IGNORECASE)


def describe_coupon_market(
    market: str, *, home_name: str, away_name: str, home_team_id: int, away_team_id: int
) -> dict[str, Any] | None:
    """Return a machine-readable settlement rule for a known model market."""
    label = market.strip()
    normalized = label.casefold()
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
            "outcome": total_market.group(2).casefold(),
        }

    team_total = _TEAM_TOTAL.fullmatch(label)
    if team_total:
        team_name = team_total.group(1).casefold()
        if team_name == home_name.casefold():
            side = "home"
        elif team_name == away_name.casefold():
            side = "away"
        else:
            return None
        return {
            "kind": "team_goals",
            "side": side,
            "team_id": int(home_team_id if side == "home" else away_team_id),
            "line": float(team_total.group(2).replace(",", ".")),
            "outcome": team_total.group(3).casefold(),
        }

    if normalized == f"{home_name.casefold()} kazanır ve kg yok":
        return {"kind": "combined", "outcome": "home_win_away_zero"}
    if normalized == f"{away_name.casefold()} kazanır ve kg yok":
        return {"kind": "combined", "outcome": "away_win_home_zero"}
    if normalized == f"{home_name.casefold()} kazanır ve 2,5 üst":
        return {"kind": "combined", "outcome": "home_win_over_2_5"}
    if normalized == f"{away_name.casefold()} kazanır ve 2,5 üst":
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
    if not selection_statuses or any(status == "pending" for status in selection_statuses):
        return "pending"
    if any(status == "lost" for status in selection_statuses):
        return "lost"
    if any(status == "won" for status in selection_statuses):
        return "won"
    return "void"
