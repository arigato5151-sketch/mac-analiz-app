from data_pipeline.fetch_iddaa_odds import (
    IDDAA_COMPETITION_IDS,
    TEAM_ALIASES,
    competition_league_ids,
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


def test_cup_fixtures_without_iddaa_odds_are_tracked_separately() -> None:
    assert {66, 96, 181}.issubset(LEAGUES_BY_ID)
    assert {66, 96, 181}.isdisjoint(
        IDDAA_COMPETITION_IDS.keys()
    )

