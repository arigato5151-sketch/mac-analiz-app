import pandas as pd

from app.forecast import cup_elo_goal_means, cup_strength_warning, model_match_forecast


def _match(match_id, date, league, home, away, hs, aws):
    return {
        "id": match_id,
        "match_date": pd.Timestamp(date),
        "league_id": league,
        "home_team_id": home,
        "away_team_id": away,
        "home_score": hs,
        "away_score": aws,
    }


def test_cup_elo_uses_other_competition_history_and_home_advantage():
    history = pd.DataFrame(
        [
            _match(i, date, 39, 10, 20, 3, 0)
            for i, date in enumerate(pd.date_range("2025-12-01", periods=35), start=1)
        ]
    )
    row = {
        "kickoff": pd.Timestamp("2026-02-01"),
        "league_id": 45,
        "home_team_id": 10,
        "away_team_id": 20,
    }

    means = cup_elo_goal_means(row, history)

    assert means is not None
    assert means[0] > means[1]


def test_cup_elo_ignores_matches_after_kickoff():
    history = pd.DataFrame(
        [
            *[
                _match(i, date, 39, 10, 20, 1, 1)
                for i, date in enumerate(pd.date_range("2026-01-01", periods=35), start=1)
            ],
            _match(2, "2026-02-02", 39, 10, 20, 8, 0),
        ]
    )
    row = {
        "kickoff": pd.Timestamp("2026-02-01"),
        "league_id": 45,
        "home_team_id": 10,
        "away_team_id": 20,
    }

    means = cup_elo_goal_means(row, history)

    assert means is not None
    # With only a draw beforehand, the fixture after kickoff must not distort the baseline.
    assert abs(means[0] - means[1]) < 0.25


def test_cup_warning_describes_cross_competition_elo_and_uncertainty():
    warning = cup_strength_warning(45, 0, 4)

    assert warning is not None
    assert "Elo" in warning
    assert "belirsizlik" in warning


def test_cup_forecast_runs_with_cross_competition_history_only():
    history = pd.DataFrame(
        [
            _match(i, date, 39, 10, 20, 3, 0)
            for i, date in enumerate(pd.date_range("2025-12-01", periods=35), start=1)
        ]
    )
    row = {
        "kickoff": pd.Timestamp("2026-02-01"),
        "league_id": 45,
        "home_team_id": 10,
        "away_team_id": 20,
    }

    model_match_forecast.clear()
    forecast = model_match_forecast(row, history)

    assert forecast is not None
    assert forecast["strength_method"] == "recency_weighted_elo"
    assert forecast["expected_home"] > forecast["expected_away"]
