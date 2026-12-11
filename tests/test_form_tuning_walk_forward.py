import pandas as pd

from app.forecast import tune_recent_form_prior


def _history(count: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": index + 1,
                "league_id": 1,
                "home_team_id": index % 20 + 1,
                "away_team_id": (index * 7 + 3) % 20 + 21,
                "match_date": pd.Timestamp("2025-01-01", tz="UTC")
                + pd.Timedelta(days=index),
                "home_score": 1 + index % 4,
                "away_score": (index * 3) % 3,
            }
            for index in range(count)
        ]
    )


def test_form_tuning_marks_small_sample_as_insufficient() -> None:
    result = tune_recent_form_prior(_history(80))

    assert result["status"] == "insufficient_data"
    assert result["validation_matches"] < 30
    assert result["market_metrics"] == {}


def test_form_tuning_uses_multiple_chronological_validation_windows() -> None:
    result = tune_recent_form_prior(_history(220))

    assert result["status"] == "evaluated"
    assert result["selection_folds"] >= 2
    assert result["selection_matches"] >= 40
    assert result["validation_matches"] >= 30

