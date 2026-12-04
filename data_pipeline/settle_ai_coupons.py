"""Settle saved AI coupons once their selected fixtures have final scores."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.coupon_results import (
    coupon_market_family,
    describe_coupon_market,
    settle_coupon_selection,
    settled_coupon_status,
)
from db.db_client import SupabaseRestClient

ISTANBUL = ZoneInfo("Europe/Istanbul")


def settle_pending_ai_coupons(
    db: SupabaseRestClient, *, today: date | None = None, lookback_days: int = 3650
) -> dict[str, int]:
    """Update selection and coupon statuses from authoritative final scores."""
    if not 0 <= lookback_days <= 3650:
        raise ValueError("lookback_days must be between 0 and 3650")
    reference_day = today or datetime.now(ISTANBUL).date()
    runs = db.select_all(
        "ai_coupon_runs",
        columns="id,status",
        filters={
            # Lost tickets can still have unsettled legs; continue resolving every
            # pending selection even after the coupon itself has already lost.
            "status": "in.(pending,lost)",
            "coupon_date": f"gte.{date.fromordinal(reference_day.toordinal() - lookback_days).isoformat()}",
        },
        order="id.asc",
    )
    run_status_by_id = {int(run["id"]): str(run.get("status") or "") for run in runs}
    pending_run_count = sum(status == "pending" for status in run_status_by_id.values())
    run_ids = list(run_status_by_id)
    selections: list[dict[str, Any]] = []
    for offset in range(0, len(run_ids), 100):
        chunk = run_ids[offset : offset + 100]
        if chunk:
            selections.extend(
                db.select_all(
                    "ai_coupon_selections",
                    columns="id,coupon_id,match_id,market,settlement,status",
                    filters={"coupon_id": f"in.({','.join(map(str, chunk))})"},
                    order="coupon_id.asc,id.asc",
                )
            )
    match_ids = sorted({int(row["match_id"]) for row in selections})
    matches: dict[int, dict[str, Any]] = {}
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        if chunk:
            rows = db.select_all(
                "matches",
                columns="id,status,home_score,away_score,home_team_id,away_team_id",
                filters={"id": f"in.({','.join(map(str, chunk))})"},
                order="id.asc",
            )
            matches.update({int(row["id"]): row for row in rows})
    team_ids = sorted(
        {
            int(match[team_key])
            for match in matches.values()
            for team_key in ("home_team_id", "away_team_id")
            if match.get(team_key) is not None
        }
    )
    team_names: dict[int, str] = {}
    for offset in range(0, len(team_ids), 100):
        chunk = team_ids[offset : offset + 100]
        if chunk:
            team_names.update(
                {
                    int(row["id"]): str(row["name"])
                    for row in db.select_all(
                        "teams",
                        columns="id,name",
                        filters={"id": f"in.({','.join(map(str, chunk))})"},
                        order="id.asc",
                    )
                }
            )

    grouped: dict[int, list[str]] = {}
    updates: list[tuple[int, str, dict[str, Any], str]] = []
    for selection in selections:
        coupon_id = int(selection["coupon_id"])
        status = str(selection.get("status") or "pending")
        if status == "pending":
            match = matches.get(int(selection["match_id"]), {})
            try:
                home_team_id = int(match["home_team_id"])
                away_team_id = int(match["away_team_id"])
            except (KeyError, TypeError, ValueError):
                settlement = None
            else:
                settlement = selection.get("settlement")
                if not isinstance(settlement, dict):
                    settlement = describe_coupon_market(
                        str(selection.get("market", "")),
                        home_name=team_names.get(home_team_id, ""),
                        away_name=team_names.get(away_team_id, ""),
                        home_team_id=home_team_id,
                        away_team_id=away_team_id,
                    )
            selection_for_settlement = selection | {"settlement": settlement}
            result = (
                settle_coupon_selection(selection_for_settlement, match)
                if settlement is not None
                else "void" if str(match.get("status") or "").casefold()
                in {"finished", "cancelled", "postponed", "abandoned", "walkover"}
                else None
            )
            if result is not None:
                status = result
                family = coupon_market_family(settlement) if settlement else "other"
                updates.append(
                    (int(selection["id"]), result, settlement or {}, family)
                )
        grouped.setdefault(coupon_id, []).append(status)

    settled_at = datetime.now(timezone.utc).isoformat()
    for selection_id, status, settlement, family in updates:
        db.update(
            "ai_coupon_selections",
            {
                "status": status,
                "settled_at": settled_at,
                "settlement": settlement,
                "market_family": family,
            },
            filters={"id": f"eq.{selection_id}", "status": "eq.pending"},
        )

    coupon_updates = 0
    for coupon_id, statuses in grouped.items():
        # A lost ticket remains lost, but its remaining selections still settle.
        if run_status_by_id.get(coupon_id) != "pending":
            continue
        status = settled_coupon_status(statuses)
        if status == "pending":
            continue
        db.update(
            "ai_coupon_runs",
            {"status": status, "settled_at": settled_at},
            filters={"id": f"eq.{coupon_id}", "status": "eq.pending"},
        )
        coupon_updates += 1
    return {
        "pending_coupons_checked": pending_run_count,
        "selections_settled": len(updates),
        "coupons_settled": coupon_updates,
    }
