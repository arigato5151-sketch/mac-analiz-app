from app.coupon_results import (
    describe_coupon_market,
    coupon_selection_odds,
    coupon_total_odds,
    settle_coupon_selection,
    settled_coupon_status,
)


def test_coupon_total_odds_requires_every_price_and_preserves_decimals():
    from decimal import Decimal

    assert coupon_total_odds([1.57, 1.65]) == Decimal("2.5905")
    assert coupon_total_odds([1.49, "1.51"]) == Decimal("2.2499")
    assert coupon_total_odds([]) is None
    for missing in [None, 1, "bad", float("inf"), float("nan")]:
        assert coupon_total_odds([1.65, missing]) is None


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


def test_turkish_team_names_match_database_case_normalization() -> None:
    kwargs = {
        "home_name": "İstanbulspor",
        "away_name": "Iğdır FK",
        "home_team_id": 31,
        "away_team_id": 42,
    }

    assert describe_coupon_market("ISTANBULSPOR 1,5 gol üst", **kwargs) == {
        "kind": "team_goals",
        "side": "home",
        "team_id": 31,
        "line": 1.5,
        "outcome": "üst",
    }
    assert describe_coupon_market("IĞDIR FK 0,5 gol alt", **kwargs) == {
        "kind": "team_goals",
        "side": "away",
        "team_id": 42,
        "line": 0.5,
        "outcome": "alt",
    }
    assert describe_coupon_market("Başakşehir 1,5 gol üst", **kwargs) is None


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


def test_turkish_btts_labels_prices_and_results() -> None:
    teams = dict(home_name="Iğdır", away_name="İzmir", home_team_id=1, away_team_id=2)
    quote = {"odds": {"source": "iddaa.com", "markets": [
        {"market_name": "Karşılıklı Gol / Toplam", "sport_type": 2, "market_id": 89,
         "selections": [{"name": "Var", "odds": 1.66}, {"name": "Yok", "odds": 1.72}]}
    ]}}
    for suffix, outcome, price in [("Var", "yes", 1.66), ("Yok", "no", 1.72)]:
        for prefix in ("Karşılıklı gol · ", "KARŞILIKLI GOL ", "karşilikli gol · "):
            rule = describe_coupon_market(prefix + suffix, **teams)
            assert rule == {"kind": "btts", "outcome": outcome}
            assert coupon_selection_odds(quote, rule) == price
            for home, away in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                match = dict(status="finished", home_score=home, away_score=away)
                won = (home > 0 and away > 0) == (outcome == "yes")
                assert settle_coupon_selection({"settlement": rule}, match) == (
                    "won" if won else "lost"
                )
    assert describe_coupon_market("Karşılıklı gol · Belirsiz", **teams) is None
    assert describe_coupon_market("Iğdır kazanır ve KG Yok", **teams) == {
        "kind": "combined", "outcome": "home_win_away_zero"
    }


def test_coupon_selection_odds_matches_market_and_outcome() -> None:
    quote = {
        "odds": {
            "source": "iddaa.com",
            "markets": [
                {
                    "market_name": "Maç Sonucu",
                    "selections": [
                        {"name": "1", "odds": 2.1},
                        {"name": "X", "odds": 3.2},
                        {"name": "2", "odds": 3.4},
                    ],
                },
                {
                    "market_name": "Alt/Üst 2,5",
                    "line": "2.5",
                    "selections": [
                        {"name": "Alt", "odds": 1.9},
                        {"name": "Üst", "odds": 1.8},
                    ],
                },
            ],
        }
    }

    assert coupon_selection_odds(quote, {"kind": "result", "outcome": "home"}) == 2.1
    assert coupon_selection_odds(
        quote, {"kind": "total_goals", "line": 2.5, "outcome": "üst"}
    ) == 1.8
    assert coupon_selection_odds(
        quote, {"kind": "total_goals", "line": 3.5, "outcome": "üst"}
    ) is None
    assert settled_coupon_status(["void", "void"]) == "void"
    assert settled_coupon_status(["won", "pending"]) == "pending"
