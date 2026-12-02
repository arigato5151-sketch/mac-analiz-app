from app.coupon_results import (
    describe_coupon_market,
    settle_coupon_selection,
    settled_coupon_status,
)


def test_describe_markets_as_deterministic_settlement_rules() -> None:
    kwargs = {
        "home_name": "Arsenal",
        "away_name": "Chelsea",
        "home_team_id": 10,
        "away_team_id": 20,
    }

    assert describe_coupon_market("1X", **kwargs) == {
        "kind": "double_chance",
        "outcome": "1X",
    }
    assert describe_coupon_market("2,5 gol üst", **kwargs) == {
        "kind": "total_goals",
        "line": 2.5,
        "outcome": "üst",
    }
    assert describe_coupon_market("Arsenal 1,5 gol üst", **kwargs) == {
        "kind": "team_goals",
        "side": "home",
        "team_id": 10,
        "line": 1.5,
        "outcome": "üst",
    }
    assert describe_coupon_market("Unknown market", **kwargs) is None


def test_coupon_selection_settlement_requires_final_score() -> None:
    selection = {
        "settlement": {"kind": "total_goals", "line": 2.5, "outcome": "üst"}
    }

    assert settle_coupon_selection(
        selection,
        {"status": "live", "home_score": 2, "away_score": 1},
    ) is None
    assert settle_coupon_selection(
        selection,
        {"status": "finished", "home_score": 2, "away_score": 1},
    ) == "won"
    assert settle_coupon_selection(
        selection,
        {"status": "finished", "home_score": 1, "away_score": 0},
    ) == "lost"
    assert settle_coupon_selection(
        selection,
        {"status": "cancelled", "home_score": None, "away_score": None},
    ) == "void"


def test_coupon_markets_and_accumulator_outcomes() -> None:
    assert settle_coupon_selection(
        {"settlement": {"kind": "double_chance", "outcome": "X2"}},
        {"status": "finished", "home_score": 2, "away_score": 2},
    ) == "won"
    assert settle_coupon_selection(
        {"settlement": {"kind": "btts", "outcome": "no"}},
        {"status": "finished", "home_score": 0, "away_score": 1},
    ) == "won"
    assert settle_coupon_selection(
        {"settlement": {"kind": "combined", "outcome": "home_win_over_2_5"}},
        {"status": "finished", "home_score": 2, "away_score": 1},
    ) == "won"
    assert settled_coupon_status(["won", "void", "won"]) == "won"
    assert settled_coupon_status(["won", "lost", "won"]) == "lost"
    assert settled_coupon_status(["lost", "pending"]) == "lost"
    assert settled_coupon_status(["won", "pending"]) == "pending"
    assert settled_coupon_status(["void", "void"]) == "void"
    assert settled_coupon_status(["won", "pending"]) == "pending"
