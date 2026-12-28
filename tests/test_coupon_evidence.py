from datetime import datetime, timezone

import pytest

from app.coupon_evidence import coupon_evidence
from app.coupon_results import describe_coupon_market


def reasons(market, history=None):
    fixture = {
        "home_team_id": 1, "away_team_id": 2, "home_name": "Swansea", "away_name": "QPR",
        "kickoff": datetime(2025, 1, 1, tzinfo=timezone.utc),
    }
    rule = describe_coupon_market(market, **{k: v for k, v in fixture.items() if k != "kickoff"})
    analysis = {
        "forecast": {
            "score_matrix": [[.05, .05, .1], [.3, .15, .2], [.05, .1, 0]],
            "expected_home": 0.95, "expected_away": 0.90,
        },
        "history": history or [],
    }
    return coupon_evidence(fixture, analysis, {"market": market, "settlement": rule})


def test_qpr_under_counts_own_goals_and_opponent_concessions_across_venues():
    history = [
        {"status": "finished", "match_date": f"2024-12-{day:02d}T12:00:00Z",
         "home_team_id": h, "away_team_id": a, "home_score": x, "away_score": y}
        for day, (h, a, x, y) in enumerate([
            (2, 3, 0, 5), (4, 2, 4, 1), (2, 5, 1, 3), (6, 2, 4, 2),
            (1, 5, 3, 1), (4, 1, 1, 0), (1, 3, 3, 0),
        ], 1)
    ]
    history += [history[0], history[1] | {"status": "scheduled"},
                history[1] | {"match_date": "2025-01-02T12:00:00Z"}]
    options = reasons("QPR 1,5 gol alt", history)
    assert "QPR son 4 maçta 3 kez en fazla 1 gol attı" in options["F"]
    assert "Swansea son 3 maçta 3 kez en fazla 1 gol yedi" in options["F"]
    assert "0–1 gol olasılığı %70,0" in options["M"]
    for text in options.values():
        assert "BTTS" not in text and "1-2 (%20,0)" in text
        assert len(text) <= 300


@pytest.mark.parametrize(("market", "support", "risk"), [
    ("Karşılıklı gol · Var", "1-2", "1-0"),
    ("Karşılıklı gol · Yok", "1-0", "1-2"),
    ("X2", "1-2", "1-0"),
    ("Maç sonucu 1 · Swansea", "1-0", "1-2"),
])
def test_market_scores_respect_result_rules(market, support, risk):
    options = reasons(market)
    assert set(options) == {"M"}
    assert f"destekleyen en olası skor {support}" in options["M"]
    assert f"bozan en olası skor {risk}" in options["M"]


def test_total_and_team_thresholds_use_distinct_score_distributions():
    assert "0–2 gol olasılığı %70,0" in reasons("2,5 gol üst")["M"]
    assert "0–1 gol olasılığı %85,0" in reasons("Swansea 1,5 gol alt")["M"]
    assert "QPR galibiyeti %35,0" in reasons("X2")["M"]
