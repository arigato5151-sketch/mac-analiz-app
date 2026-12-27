from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

from app import performance
from app.ai_match_analysis import _iddaa_odds_context, iddaa_odds_revision
from app.coupon_results import coupon_selection_odds
from app.market_mapping import iddaa_fair_probabilities


def test_team_search_handles_punctuation_and_turkish_i():
    screen = AppTest.from_string("""
from datetime import date
import pandas as pd
from app.main import render_analysis
matches = [{"id": 1, "league_id": 3, "home_team_id": 11, "away_team_id": 12,
            "status": "scheduled", "match_date": "2099-01-01T12:00:00Z"}]
teams = pd.DataFrame({"id": [11, 12], "name": ["İstanbulspor", "Iğdır FK"]})
render_analysis(matches, [], [], teams, pd.DataFrame(), date(2099, 1, 1))
""").run()
    for query, count in (("[", "0"), (".", "0"), ("istanbul", "1"), ("IĞDIR", "1")):
        screen.text_input[0].input(query).run()
        assert not screen.exception
        assert screen.metric[0].value == count


def _market(sport, code, name, labels, prices, line=None):
    return {
        "sport_type": sport, "market_id": code, "market_name": name, "line": line,
        "selections": [{"name": key, "odds": price} for key, price in zip(labels, prices)],
    }


def test_full_time_prices_do_not_depend_on_market_order():
    labels = ["1", "0", "2"]
    markets = [
        _market(2, 36, "Yarı Sonucu", labels, [3.06, 2.42, 2.32]),
        _market(2, 100, "Taraf", labels, [1.45, 3.78, 3.63], "1"),
        _market(2, 88, "Taraf", labels, [3.41, 2.09, 2.52]),
        _market(1, 1, "Taraf", labels, [2.91, 3.06, 2.00]),
        _market(2, 60, "Yarı Alt/Üst", ["Alt", "Üst"], [1.7, 2.1], "2.5"),
        _market(2, 101, "Maç Sonucu Alt/Üst", ["Alt", "Üst"], [1.83, 1.6], "2.5"),
        _market(2, 603, "Maç Sonucu Alt/Üst", ["Alt", "Üst"], [1.1, 4.2], "2.5"),
        _market(2, 720, "Yarı Bazlı Goller", ["Var", "Yok"], [2.3, 1.4]),
        _market(2, 89, "Karşılıklı Gol / Toplam", ["Var", "Yok"], [1.9, 1.8]),
        _market(2, 77, "Taraf", ["1 ve 0", "1 ve 2", "0 ve 2"], [1.1, 1.6, 1.3]),
        _market(2, 92, "Taraf", ["1 ve 0", "1 ve 2", "0 ve 2"], [1.3, 1.2, 1.5]),
    ]
    for ordered in (markets, markets[::-1]):
        quote = {"odds": {"source": "iddaa.com", "markets": ordered}}
        assert coupon_selection_odds(quote, {"kind": "result", "outcome": "draw"}) == 3.06
        assert coupon_selection_odds(quote, {"kind": "double_chance", "outcome": "1X"}) == 1.3
        assert coupon_selection_odds(quote, {"kind": "btts", "outcome": "yes"}) == 1.9
        assert coupon_selection_odds(quote, {"kind": "total_goals", "line": 2.5, "outcome": "üst"}) == 1.6
        probs = iddaa_fair_probabilities(quote["odds"])
        assert probs["1X2"][0] == pytest.approx((1 / 2.91) / (1 / 2.91 + 1 / 3.06 + 1 / 2))
        assert probs["Toplam gol 2,5 üst"][0] == pytest.approx(1.83 / (1.83 + 1.6))
        context = _iddaa_odds_context(quote)
        assert [m["market_id"] for m in context["markets"] if m["kind"] == "result"] == ["1"]


def test_same_odds_on_later_poll_are_current_but_price_changes_invalidate():
    quote = {"captured_at": "09:00", "odds": {"markets": [{"odds": 1.9}]}}
    revision = iddaa_odds_revision(quote)
    assert revision == iddaa_odds_revision(quote | {"captured_at": "11:00", "source_updated_at": "10:59"})
    assert revision != iddaa_odds_revision(quote | {"odds": {"markets": [{"odds": 2.0}]}})


def _forecast():
    return {
        "match_id": 1, "league_name": "Serie B", "season": 2026,
        "match_date": "2026-12-20T13:00:00Z", "predicted_at": "2026-12-20T12:30:00Z",
        "prob_home_win": .5, "prob_draw": .3, "prob_away_win": .2, "actual_result": "draw",
        "prob_btts": .6, "btts_actual": False, "prob_over_2_5": .2, "over_2_5_actual": False,
        "iddaa_market_probs": {"1X2": [.4, .3, .3], "Toplam gol 2,5 üst": [.4, .6],
                               "Karşılıklı gol (KG Var)": [.55, .45]},
    }


def test_latest_pre_match_selection_excludes_kickoff_and_late_predictions():
    row = _forecast()
    assert performance.latest_pre_match_records([
        row, row | {"predicted_at": "2026-12-20T10:00:00Z"},
        row | {"predicted_at": row["match_date"]}, row | {"predicted_at": "invalid"},
        row | {"match_id": 2, "predicted_at": "2026-12-20T14:30:00Z"},
    ]) == [row]


def test_comparison_matches_three_markets_and_uses_consistent_binary_brier():
    rows = [_forecast()]
    table = performance.market_performance_rows(rows).set_index("Pazar")
    comparison, count = performance.model_vs_iddaa_rows(rows)
    assert count == 1
    assert len(table) == len(comparison) == 3
    assert table.loc["Toplam gol 2,5 üst", "Doğru"] == 1
    assert table.loc["Karşılıklı gol (KG Var)", "Brier"] == pytest.approx(.36)
    for _, result in comparison.iterrows():
        assert result["Model Brier"] == pytest.approx(table.loc[result["Pazar"], "Brier"])


def test_segments_group_independently_across_seasons_leagues_and_horizons():
    row = _forecast()
    records = [row, row | {"match_id": 2, "season": 2025, "predicted_at": "2026-12-20T08:00:00Z"},
               row | {"match_id": 3, "league_name": "Serie A"}]
    for field, table in performance.segmented_core_market_rows(records).items():
        assert not table.duplicated([field, "Pazar"]).any()
        assert table.groupby("Pazar")["Örnek"].sum().tolist() == [3, 3, 3]
        assert all(value == pytest.approx(.36) for value in table[table["Pazar"] == "Karşılıklı gol (KG Var)"]["Brier"])


def test_forecast_loading_excludes_future_odds_and_orders_versions(monkeypatch):
    class Client:
        def select_all(self, table, **kwargs):
            assert table == "forecast_evaluation_results"
            assert "model_version.asc" in kwargs["order"]
            return [_forecast() | {"odds_captured_at": "2026-12-20T12:31:00Z",
                                   "iddaa_market_probabilities": {"1X2": [.5, .3, .2]}}]

    monkeypatch.setattr(performance, "get_db", Client)
    performance.load_forecast_evaluation_results.clear()
    records = performance.load_forecast_evaluation_results(date(2026, 12, 1), date(2026, 12, 21))
    assert records[0]["odds_captured_at"] is None
    performance.load_forecast_evaluation_results.clear()


def test_snapshot_comparison_requires_matching_fixture_and_capture(monkeypatch):
    early, late = "2026-12-20T10:00:00Z", "2026-12-20T11:00:00Z"
    market = _market(1, 1, "Taraf", ["1", "0", "2"], [2, 3, 4])

    class Client:
        def select_all(self, table, **kwargs):
            assert table == "odds_quote_history"
            assert kwargs["filters"]["bookmaker"] == "eq.iddaa.com"
            return [
                {"match_id": match, "captured_at": timestamp, "odds": {"markets": [market]}}
                for match, timestamp in [(1, early), (1, late), (2, early)]
            ]

    monkeypatch.setattr(performance, "get_db", Client)
    performance.load_snapshot_prices.clear()
    prices = performance.load_snapshot_prices(((1, early), (2, late)))
    assert list(prices) == [(1, early)]
    assert "1X2" in prices[1, early]
    performance.load_snapshot_prices.clear()
