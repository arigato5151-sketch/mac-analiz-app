from datetime import date

from data_pipeline.daily_telegram_report import build_daily_report, market_category


def test_market_category_identifies_full_match_and_half_markets() -> None:
    assert market_category(
        {
            "market_name": "Maç Sonucu",
            "selections": [
                {"name": "1"},
                {"name": "X"},
                {"name": "2"},
            ],
        }
    ) == "Maç sonucu (1X2)"
    assert market_category(
        {
            "market_name": "İlk Yarı Alt/Üst 0,5",
            "selections": [{"name": "Alt"}, {"name": "Üst"}],
        }
    ) == "İlk yarı alt/üst"
    assert market_category(
        {
            "market_name": "2. Yarı Sonucu",
            "selections": [{"name": "1"}, {"name": "X"}, {"name": "2"}],
        }
    ) == "İkinci yarı sonucu"
    assert market_category(
        {
            "market_id": "60",
            "market_name": "Yarı Alt/Üst",
            "line": 1.5,
            "selections": [{"name": "Alt"}, {"name": "Üst"}],
        }
    ) == "Yarı alt/üst"
    assert market_category(
        {
            "market_id": "89",
            "market_name": "Karşılıklı Gol / Toplam",
            "selections": [{"name": "Var"}, {"name": "Yok"}],
        }
    ) == "Karşılıklı gol"
    assert market_category(
        {
            "market_id": "603",
            "market_name": "Maç Sonucu Alt/Üst",
            "line": 1.5,
            "selections": [{"name": "Alt"}, {"name": "Üst"}],
        }
    ) == "Takım golü"


def test_daily_report_counts_odds_reasons_market_types_and_ai() -> None:
    matches = [
        {"id": 1, "league_id": 39, "home_team_id": 10, "away_team_id": 11},
        {"id": 2, "league_id": 999, "home_team_id": 12, "away_team_id": 13},
        {"id": 3, "league_id": 39, "home_team_id": 14, "away_team_id": 15},
    ]
    quotes = [
        {
            "match_id": 1,
            "odds": {
                "source": "iddaa.com",
                "markets": [
                    {
                        "market_name": "Maç Sonucu",
                        "selections": [
                            {"name": "1", "odds": 2.0},
                            {"name": "X", "odds": 3.0},
                            {"name": "2", "odds": 4.0},
                        ],
                    },
                    {
                        "market_name": "İlk Yarı Alt/Üst 0,5",
                        "selections": [
                            {"name": "Alt", "odds": 2.1},
                            {"name": "Üst", "odds": 1.7},
                        ],
                    },
                ],
            },
        },
        {"match_id": 3, "odds": {"source": "iddaa.com", "markets": []}},
    ]
    analyses = [{"match_id": 1, "analysis_json": {"ai_analysis": "Kısa yorum"}}]
    diagnostics = [
        {
            "match_id": 2,
            "reason_code": "competition_not_mapped",
            "reason_detail": {},
        },
        {
            "match_id": 3,
            "reason_code": "event_without_priced_markets",
            "reason_detail": {},
        },
    ]

    report = build_daily_report(
        match_day=date(2026, 12, 2),
        matches=matches,
        quotes=quotes,
        diagnostics=diagnostics,
        analyses=analyses,
        teams={
            10: "Arsenal",
            11: "Chelsea",
            12: "Takım B",
            13: "Takım C",
            14: "Takım D",
            15: "Takım E",
        },
    )

    assert "Oranı olan maç: 1 / 3" in report
    assert "Lig IdDaa katalog eşlemesinde tanımlı değil: 1 — Takım B – Takım C" in report
    assert "Bülten maçı eşleşmiş, fiyatlı market sunulmamış: 1 — Takım D – Takım E" in report
    assert "Maç sonucu (1X2): 1 maç" in report
    assert "İlk yarı alt/üst: 1 maç" in report
    assert "AI yorumu üretilen maç: 1 / 3" in report
    assert "AI yorumu üretilmeyen maç: 2" in report
