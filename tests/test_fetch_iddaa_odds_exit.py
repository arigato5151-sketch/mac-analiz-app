import sys
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from data_pipeline import fetch_iddaa_odds as odds


def _run(monkeypatch, unmatched: int, total: int) -> None:
    summary = {"events_unmatched": unmatched, "events_for_day": total, "quotes_saved": total - unmatched}
    monkeypatch.setattr(sys, "argv", ["fetch_iddaa_odds"])
    monkeypatch.setattr(
        odds, "get_settings",
        lambda: SimpleNamespace(supabase_url="u", supabase_service_role_key="k"),
    )
    monkeypatch.setattr(odds, "SupabaseRestClient", lambda *args: object())
    monkeypatch.setattr(odds, "import_daily_odds", lambda *args, **kwargs: summary)
    monkeypatch.setattr(odds, "write_github_summary", lambda *args: None)
    odds.main()


def test_few_unmatched_events_do_not_fail_the_step(monkeypatch):
    _run(monkeypatch, unmatched=2, total=40)


def test_mostly_unmatched_bulletin_fails(monkeypatch):
    with pytest.raises(SystemExit) as error:
        _run(monkeypatch, unmatched=30, total=40)
    assert error.value.code == 2


def test_tomorrow_uses_istanbul_date_and_preserves_retry_mode(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return datetime(2026, 12, 30, 22, tzinfo=timezone.utc).astimezone(tz)

    calls = []

    def collect(db, **kwargs):
        calls.append(kwargs)
        return {"events_unmatched": 0, "quotes_saved": 0}

    monkeypatch.setattr(odds, "datetime", Clock)
    monkeypatch.setattr(odds, "get_settings", lambda: SimpleNamespace(
        supabase_url="url", supabase_service_role_key="test"
    ))
    monkeypatch.setattr(odds, "SupabaseRestClient", lambda *args: object())
    monkeypatch.setattr(odds, "import_daily_odds", collect)
    monkeypatch.setattr(odds, "write_github_summary", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["fetch_iddaa_odds", "--tomorrow", "--allow-partial-retry"])
    odds.main()
    assert calls == [{"match_day": date(2027, 1, 1), "only_uncovered": True}]


@pytest.mark.parametrize("previous,expected", [(None, 1), (0, 1), (1.65, 0)])
def test_retry_requires_priced_iddaa_quote(monkeypatch, previous, expected):
    kickoff = datetime(2026, 12, 28, 18, tzinfo=timezone.utc)
    event = {"i": 99, "ci": 1, "d": int(kickoff.timestamp()), "hn": "Ajax", "an": "PSV",
             "m": [{"st": 1, "t": 1, "o": [{"odd": 1.8}]}]}
    monkeypatch.setattr(odds, "fetch_bulletin", lambda session: ([], [event], {}))
    monkeypatch.setattr(odds, "competition_league_ids", lambda competitions: {1: 39})
    inserted = []

    class Db:
        def select_all(self, table, **kwargs):
            if table == "teams":
                return [{"id": 1, "name": "Ajax"}, {"id": 2, "name": "PSV"}]
            assert table == "matches"
            return [{"id": 6, "league_id": 39, "home_team_id": 1, "away_team_id": 2,
                     "match_date": kickoff.isoformat(), "status": "scheduled"}]

        def rpc(self, name, params):
            assert name == "latest_iddaa_quotes" and params == {"p_match_ids": [6]}
            if previous is None:
                return []
            return [{"match_id": 6, "odds": {"markets": [{"selections": [{"odds": previous}]}]}}]

        def insert(self, table, rows):
            assert table == "odds_quote_history"
            inserted.extend(rows)

        def upsert(self, table, rows, **kwargs):
            assert table == "match_odds_diagnostics"

    summary = odds.import_daily_odds(Db(), match_day=kickoff.date(), only_uncovered=True)
    assert summary["events_matched"] == 1
    assert len(inserted) == summary["quotes_saved"] == expected
