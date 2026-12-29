from __future__ import annotations

from datetime import date
from typing import Any
from unittest.mock import Mock

from data_pipeline import fetch_results


class FakeDb:
    def __init__(self, match: dict[str, Any]) -> None:
        self.match = dict(match)
        self.updates: list[dict[str, Any]] = []

    def select_all(self, table: str, **_: Any) -> list[dict[str, Any]]:
        if table == "teams":
            return [{"id": 1, "name": "Home"}, {"id": 2, "name": "Away"}]
        return [dict(self.match)]

    def update(self, table: str, values: dict[str, Any], *, filters: dict[str, Any]) -> None:
        assert table == "matches"
        assert filters == {"id": "eq.100"}
        self.updates.append(dict(values))
        self.match.update(values)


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


def test_sync_results_keeps_existing_halftime_when_api_returns_null(monkeypatch) -> None:
    db = FakeDb({
        **_fixture(1, 0),
        "home_halftime_score_source": "football-data.co.uk",
        "away_halftime_score_source": "football-data.co.uk",
    })
    api = Mock()
    api.get.return_value = [{
        "teams": {
            "home": {"id": 1, "name": "Home"},
            "away": {"id": 2, "name": "Away"},
        }
    }]
    monkeypatch.setattr(
        fetch_results, "transform_fixtures", lambda _: (None, [_fixture(None, None)])
    )

    fetch_results.sync_results(api, db, match_date=date(2026, 9, 12))

    assert db.match["home_halftime_score"] == 1
    assert db.match["away_halftime_score"] == 0
    assert db.match["home_halftime_score_source"] == "football-data.co.uk"
    assert db.match["away_halftime_score_source"] == "football-data.co.uk"
    assert "home_halftime_score" not in db.updates[0]
    assert "away_halftime_score" not in db.updates[0]
    assert "home_halftime_score_source" not in db.updates[0]
    assert "away_halftime_score_source" not in db.updates[0]


def test_sync_results_tags_api_halftime_only_when_stored_value_is_null(monkeypatch) -> None:
    db = FakeDb(_fixture(None, None))
    api = Mock()
    api.get.return_value = [{
        "teams": {
            "home": {"id": 1, "name": "Home"},
            "away": {"id": 2, "name": "Away"},
        }
    }]
    monkeypatch.setattr(
        fetch_results, "transform_fixtures", lambda _: (None, [_fixture(1, 0)])
    )

    fetch_results.sync_results(api, db, match_date=date(2026, 9, 12))

    assert db.match["home_halftime_score"] == 1
    assert db.match["away_halftime_score"] == 0
    assert db.match["home_halftime_score_source"] == "api-football"
    assert db.match["away_halftime_score_source"] == "api-football"
