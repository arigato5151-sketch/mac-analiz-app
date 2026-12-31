from collections import Counter
from datetime import date

from data_pipeline.fetch_iddaa_fixtures import _team_ids
from data_pipeline.fetch_iddaa_odds import (
    IDDAA_COMPETITION_IDS,
    TEAM_ALIASES,
    competition_league_ids,
    contextual_team_name_match,
    build_odds_diagnostics,
    _collapse_exact_duplicate_fixtures,
    event_matches_fixture_order,
    normalize_team,
    team_names_match,
)
from config.leagues import LEAGUES_BY_ID


def test_team_alias_groups_do_not_overlap_after_normalization() -> None:
    owners: dict[str, set[str]] = {}
    for canonical, aliases in TEAM_ALIASES.items():
        for name in (canonical, *aliases):
            normalized = normalize_team(name)
            owners.setdefault(normalized, set()).add(canonical)

    collisions = {name: groups for name, groups in owners.items() if len(groups) > 1}
    assert collisions == {}


def test_sporting_names_do_not_cross_match_distinct_clubs() -> None:
    assert team_names_match("Sporting Lisbon", "Sporting CP") is False
    assert team_names_match("Sporting Lisbon", "Sporting Lizbon") is True


def test_exact_and_common_suffix_names_match() -> None:
    assert team_names_match("Bayern München", "Bayern Munich") is True
    assert team_names_match("Queens Park Rangers", "QPR") is True


def test_ipswich_bulletin_uses_senior_history_even_with_cup_league_id() -> None:
    teams = [
        {"id": 57, "name": "Ipswich", "league_id": 48},
        {"id": 11996, "name": "Ipswich Wanderers", "league_id": 45},
        {"id": 20094, "name": "Ipswich Town U21", "league_id": 1156},
        {"id": 1886843505, "name": "Ipswich Town", "league_id": 39},
        {"id": 49, "name": "Chelsea", "league_id": 39},
    ]
    ids, created = _team_ids(teams, [
        ({"hn": "Ipswich Town", "an": "Chelsea"}, 39),
        ({"hn": "Chelsea", "an": "Ipswich Town U-21"}, 1156),
    ])
    assert ids == {"ipswich town": 57, "chelsea": 49, "ipswich town u21": 20094}
    assert created == []
    assert event_matches_fixture_order("Ipswich Town", "Chelsea", "Ipswich", "Chelsea")
    assert not team_names_match("Ipswich Town", "Ipswich Wanderers")


def test_youth_teams_cannot_match_senior_or_other_age_groups() -> None:
    for left, right in [
        ("Ipswich Town", "Ipswich Town U21"),
        ("Ipswich", "Ipswich Town U-21"),
        ("Manchester United Under 21", "Manchester United U23"),
        ("Chelsea U19", "Chelsea"),
    ]:
        for match in (team_names_match, contextual_team_name_match):
            assert not match(left, right)
            assert not match(right, left)
    assert team_names_match("Ipswich Town Under-21", "Ipswich Town U21")


def test_turkish_cup_iddaa_team_names_match_app_fixtures() -> None:
    assert team_names_match("Ankara Keçiörengücü", "Keçiörengücü")
    assert team_names_match("Sebat Spor Kulübü", "Sebat Gençlikspor")


def test_equivalent_source_duplicate_fixtures_collapse_to_api_match() -> None:
    candidates = [
        {
            "id": 1654407,
            "league_id": 206,
            "match_date": "2026-12-24T12:00:00+00:00",
            "_home_name": "Keçiörengücü",
            "_away_name": "Kocaelispor",
        },
        {
            "id": 3452265,
            "league_id": 206,
            "match_date": "2026-12-24T12:00:00+00:00",
            "_home_name": "Ankara Keçiörengücü",
            "_away_name": "Kocaelispor",
        },
    ]

    collapsed = _collapse_exact_duplicate_fixtures(candidates)

    assert [row["id"] for row in collapsed] == [1654407]


def test_odds_event_must_match_fixture_home_away_order() -> None:
    assert event_matches_fixture_order("Arsenal", "Chelsea", "Arsenal", "Chelsea")
    assert not event_matches_fixture_order("Chelsea", "Arsenal", "Arsenal", "Chelsea")


def test_domestic_cups_are_tracked_and_mapped_from_iddaa_refs() -> None:
    expected = {
        45: 56156,
        48: 17,
        143: 150,
        137: 35,
        81: 43,
        206: 63,
        90: 121,
        147: 58091,
    }

    assert set(expected).issubset(LEAGUES_BY_ID)
    competitions = [
        {"i": IDDAA_COMPETITION_IDS[league_id], "cref": cref, "si": "1"}
        for league_id, cref in expected.items()
    ]

    assert competition_league_ids(competitions) == {
        IDDAA_COMPETITION_IDS[league_id]: league_id
        for league_id in expected
    }


def test_iddaa_non_football_competitions_are_not_mapped_as_cups() -> None:
    assert competition_league_ids([{"i": 2337, "cref": 2464, "si": "23"}]) == {}


def test_odds_diagnostics_classify_missing_prices_with_fixture_reasons() -> None:
    matches = [
        {"id": 1, "league_id": 900},
        {"id": 2, "league_id": 39},
        {"id": 3, "league_id": 39},
        {"id": 4, "league_id": 39},
        {"id": 5, "league_id": 39},
        {"id": 6, "league_id": 39},
    ]
    rows = build_odds_diagnostics(
        matches=matches,
        mapped_leagues={39},
        events_by_league=Counter({39: 2}),
        matched_event_by_fixture={
            5: {"event_id": 50, "home": "Home", "away": "Away", "priced_market_count": 3},
            6: {"event_id": 60, "home": "Home 2", "away": "Away 2", "priced_market_count": 0},
        },
        unmatched_details=[
            {
                "league_id": 39,
                "home": "Home Variant",
                "away": "Away Variant",
                "kickoff": "2026-12-02T18:00:00+03:00",
                "reason": "no_unique_team_pair_match",
                "candidate_fixtures": [{"match_id": 3}],
            }
        ],
        match_day=date(2026, 12, 2),
        checked_at="2026-12-02T12:00:00+00:00",
    )

    assert {row["match_id"]: row["reason_code"] for row in rows} == {
        1: "competition_not_mapped",
        2: "fixture_not_in_iddaa_bulletin",
        3: "event_fixture_match_failed",
        4: "fixture_not_in_iddaa_bulletin",
        5: "odds_available",
        6: "event_without_priced_markets",
    }
    assert rows[2]["reason_detail"]["related_unmatched_events"][0]["event_home"] == "Home Variant"


def test_portugal_cup_bulletin_uses_verified_competition_and_existing_teams():
    assert competition_league_ids([
        {"i": 1904, "si": "1", "cref": 207, "n": "Portekiz Kupası"},
        {"i": 59256, "si": "1", "cref": -59256, "n": "Portekiz Kupası"},
    ]) == {1904: 96}
    assert 96 in LEAGUES_BY_ID
    teams = [{"id": 4744, "league_id": 96, "name": "Felgueiras 1932"},
             {"id": 15130, "league_id": 96, "name": "Estrela"},
             {"id": 4839, "league_id": 96, "name": "Estrela Vendas Novas"}]
    identities, created = _team_ids(teams, [({"hn": "FC Felgueiras 1932", "an": "CF Estrela"}, 96)])
    assert not created
    assert identities == {"felgueiras 1932": 4744, "estrela": 15130}


def test_cup_fixtures_without_iddaa_odds_are_tracked_separately() -> None:
    assert {66, 181}.issubset(LEAGUES_BY_ID)
    assert {66, 181}.isdisjoint(
        IDDAA_COMPETITION_IDS.keys()
    )

