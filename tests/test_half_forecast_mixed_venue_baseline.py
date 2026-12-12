import pandas as pd

from app.forecast import model_half_forecast


def test_equal_team_strength_preserves_home_and_away_league_means() -> None:
    rows = []
    for index in range(20):
        rows.append(
            {
                "id": index + 1,
                "league_id": 1,
                "home_team_id": 100 + index,
                "away_team_id": 200 + index,
                "match_date": pd.Timestamp("2026-01-01", tz="UTC")
                + pd.Timedelta(days=index),
                "home_score": 2,
                "away_score": 1,
                "home_halftime_score": 2,
                "away_halftime_score": 1,
            }
        )

    # Both target teams have the same recent record: two matches at home and
    # two away, so their mixed venue scoring/conceding means equal the common base.
    for index in range(4):
        home = index < 2
        rows[index].update(
            {
                "home_team_id": 10 if home else 30 + index,
                "away_team_id": 40 + index if home else 10,
                "home_score": 2,
                "away_score": 1,
                "home_halftime_score": 2,
                "away_halftime_score": 1,
            }
        )
        rows[index + 4].update(
            {
                "home_team_id": 20 if home else 50 + index,
                "away_team_id": 60 + index if home else 20,
                "home_score": 2,
                "away_score": 1,
                "home_halftime_score": 2,
                "away_halftime_score": 1,
            }
        )

    result = model_half_forecast(
        {
            "league_id": 1,
            "home_team_id": 10,
            "away_team_id": 20,
            "kickoff": pd.Timestamp("2026-02-01", tz="UTC"),
        },
        pd.DataFrame(rows),
        half=1,
    )

    assert result is not None
    assert result["expected_home"] == 2.0
    assert result["expected_away"] == 1.0
