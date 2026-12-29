from __future__ import annotations

from datetime import date
from typing import Any
from unittest.mock import Mock

from data_pipeline import fetch_results


def _fixture(halftime_home: int | None, halftime_away: int | None) -> dict[str, Any]:
    return {
        "id": 100,
        "league_id": 39,
        "home_team_id": 1,
        "away_team_id": 2,
        "match_date": "2026-09-12T14:00:00+00:00",
        "status": "finished",
        "home_score": 2,
        "away_score": 1,
        "home_halftime_score": halftime_home,
        "away_halftime_score": halftime_away,
    }


def test_sync_results_never_applies_senior_score_to_youth_fixture(monkeypatch) -> None:
    api = Mock()
    api.get.return_value = [{"teams": {
        "home": {"id": 57, "name": "Ipswich"},
        "away": {"id": 49, "name": "Chelsea"},
    }}]
    senior = dict(_fixture(1, 0), home_team_id=57, away_team_id=49)
    monkeypatch.setattr(fetch_results, "transform_fixtures", lambda _: (None, [senior]))
    db = Mock()
    db.select_all.side_effect = [
        [],
        [dict(senior, id=101, home_team_id=20094)],
        [{"id": 20094, "name": "Ipswich Town U21"}, {"id": 49, "name": "Chelsea"}],
    ]
    fetch_results.sync_results(api, db, match_date=date(2026, 9, 12))
    db.update.assert_not_called()
