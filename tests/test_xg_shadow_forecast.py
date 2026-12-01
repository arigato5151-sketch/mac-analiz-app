from __future__ import annotations

import pandas as pd

from app.forecast import _expected_goal_means


def _history(*, xg_rows: int = 36) -> pd.DataFrame:
    dates = pd.date_range("2026-10-01", periods=36, freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "id": range(1, 37),
            "league_id": [1] * 36,
            "home_team_id": [10] * 36,
            "away_team_id": [20] * 36,
            "match_date": dates,
            "home_score": [1] * 36,
            "away_score": [0] * 36,
            "home_xg": [2.5 if index < xg_rows else None for index in range(36)],
            "away_xg": [0.3 if index < xg_rows else None for index in range(36)],
        }
    )


def _fixture() -> dict[str, object]:
    return {
        "league_id": 1,
        "home_team_id": 10,
        "away_team_id": 20,
        "kickoff": pd.Timestamp("2026-12-01", tz="UTC"),
    }


def test_xg_shadow_uses_xg_and_ignores_matches_after_kickoff() -> None:
    history = _history()
    history.loc[35, "match_date"] = pd.Timestamp("2026-12-02", tz="UTC")

    means = _expected_goal_means(_fixture(), history, 5.0, use_xg=True)

    assert means is not None
    assert means[0] > means[1]


def test_xg_shadow_skips_sparse_league_xg_history() -> None:
    means = _expected_goal_means(_fixture(), _history(xg_rows=29), 5.0, use_xg=True)

    assert means is None


def test_xg_shadow_skips_teams_with_fewer_than_three_recent_xg_matches() -> None:
    means = _expected_goal_means(_fixture(), _history(xg_rows=32), 5.0, use_xg=True)

    assert means is None


def test_baseline_goal_means_ignore_xg_fields() -> None:
    history = _history()
    baseline = _expected_goal_means(_fixture(), history, 5.0)
    altered_xg = history.assign(home_xg=8.0, away_xg=0.0)

    altered = _expected_goal_means(_fixture(), altered_xg, 5.0)

    assert baseline == altered
