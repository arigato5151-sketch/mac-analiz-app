import sys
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
