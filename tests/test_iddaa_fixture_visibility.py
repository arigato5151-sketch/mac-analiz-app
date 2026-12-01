from datetime import datetime, timezone

from data_pipeline.fetch_iddaa_fixtures import _stale_fixture_ids


def test_stale_cleanup_preserves_api_backed_cup_fixtures() -> None:
    now = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
    matches = [
        {
            "id": 101,
            "league_id": 45,
            "match_date": "2026-12-02T18:00:00Z",
            "status": "scheduled",
        },
        {
            "id": 202,
            "league_id": 39,
            "match_date": "2026-12-02T18:00:00Z",
            "status": "scheduled",
        },
        {
            "id": 303,
            "league_id": 48,
            "match_date": "2026-12-02T18:00:00Z",
            "status": "scheduled",
        },
    ]

    hidden = _stale_fixture_ids(
        matches,
        seen_existing_ids=set(),
        seen_ids=set(),
        current_utc=now,
    )

    assert hidden == [202]
