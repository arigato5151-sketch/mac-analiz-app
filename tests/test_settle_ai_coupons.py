from datetime import date

from data_pipeline.settle_ai_coupons import settle_pending_ai_coupons


class FakeDatabase:
    def __init__(self) -> None:
        self.updates: list[tuple[str, dict, dict]] = []

    def select_all(self, table, **kwargs):
        if table == "ai_coupon_runs":
            return [{"id": 10, "status": "pending"}]
        if table == "ai_coupon_selections":
            return [
                {
                    "id": 100,
                    "coupon_id": 10,
                    "match_id": 1,
                    "market": "2,5 gol üst",
                    "status": "pending",
                },
                {
                    "id": 101,
                    "coupon_id": 10,
                    "match_id": 2,
                    "market": "Unknown market",
                    "status": "pending",
                },
            ]
        if table == "matches":
            return [
                {
                    "id": 1,
                    "status": "finished",
                    "home_score": 2,
                    "away_score": 1,
                    "home_team_id": 11,
                    "away_team_id": 12,
                },
                {
                    "id": 2,
                    "status": "finished",
                    "home_score": 1,
                    "away_score": 0,
                    "home_team_id": 21,
                    "away_team_id": 22,
                },
            ]
        if table == "teams":
            return [
                {"id": 11, "name": "Arsenal"},
                {"id": 12, "name": "Chelsea"},
                {"id": 21, "name": "Roma"},
                {"id": 22, "name": "Milan"},
            ]
        raise AssertionError(table)

    def update(self, table, values, *, filters):
        self.updates.append((table, dict(values), dict(filters)))
        return []


def test_pending_coupons_are_settled_from_final_match_results() -> None:
    db = FakeDatabase()

    result = settle_pending_ai_coupons(db, today=date(2026, 12, 1))

    assert result == {
        "pending_coupons_checked": 1,
        "selections_settled": 2,
        "coupons_settled": 1,
    }
    selection_updates = [
        item for item in db.updates if item[0] == "ai_coupon_selections"
    ]
    assert [item[1]["status"] for item in selection_updates] == ["won", "void"]
    assert selection_updates[0][1]["settlement"] == {
        "kind": "total_goals",
        "line": 2.5,
        "outcome": "üst",
    }
    assert selection_updates[0][1]["market_family"] == "total_goals"
    run_update = next(item for item in db.updates if item[0] == "ai_coupon_runs")
    assert run_update[1]["status"] == "won"
