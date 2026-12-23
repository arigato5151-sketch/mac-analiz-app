from __future__ import annotations

from typing import Any

from data_pipeline.fetch_football_data_uk import import_fixtures, parse_csv
from data_pipeline.fetch_football_data_uk import teams_match


class FakeDb:
    def __init__(self, matches: list[dict[str, Any]]) -> None:
        self.matches = matches
        self.updates: list[tuple[int, dict[str, Any]]] = []
        self.match_columns = ""

    def select_all(self, table: str, **kwargs: Any) -> list[dict[str, Any]]:
        if table == "matches":
            self.match_columns = str(kwargs.get("columns", ""))
            return [dict(match) for match in self.matches]
        if table == "teams":
            ids = {team_id for row in self.matches for team_id in (row["home_team_id"], row["away_team_id"])}
            names = {1: "Arsenal", 2: "Chelsea"}
            return [{"id": team_id, "name": names[team_id]} for team_id in ids]
        raise AssertionError(table)

    def update(self, table: str, values: dict[str, Any], *, filters: dict[str, Any]) -> None:
        assert table == "matches"
        match = next(row for row in self.matches if row["id"] == int(str(filters["id"])[3:]))
        for key, expected in filters.items():
            if expected == "is.null":
                assert match.get(key) is None
            elif key == "status":
                assert match[key] == expected.removeprefix("eq.")
        match.update(values)
        self.updates.append((int(match["id"]), dict(values)))


def _match(**overrides: Any) -> dict[str, Any]:
    return {
        "id": 100, "league_id": 39, "home_team_id": 1, "away_team_id": 2,
        "match_date": "2026-09-12T14:00:00+00:00", "status": "finished",
        "home_score": 2, "away_score": 1,
        "home_halftime_score": None, "away_halftime_score": 1,
        "home_shots": None, "away_shots": 8,
        "home_shots_on_target": None, "away_shots_on_target": None,
        "home_corners": None, "away_corners": None,
        **overrides,
    }


def test_null_statistics_are_filled_and_existing_values_are_preserved() -> None:
    csv_text = (
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,HC,AC\n"
        "12/09/26,Arsenal,Chelsea,2,1,1,1,14,8,6,3,7,2\n"
    )
    fixtures = parse_csv(csv_text, 39)
    db = FakeDb([_match()])

    report = import_fixtures(db, {39: fixtures})

    row = db.matches[0]
    assert row["home_halftime_score"] == 1
    assert row["away_halftime_score"] == 1
    assert row["home_shots"] == 14
    assert row["away_shots"] == 8
    assert row["away_shots_on_target"] == 3
    assert row["home_shots_source"] == "football-data.co.uk"
    assert report["leagues"]["E0"]["fields_to_fill"] == 6
    assert len(db.updates) == 1
    assert db.updates[0][1]["home_shots"] == 14
    assert db.updates[0][1]["home_corners_source"] == "football-data.co.uk"


def test_score_mismatch_and_ambiguous_match_are_not_written() -> None:
    fixture = parse_csv(
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,HS\n"
        "12/09/26,Arsenal,Chelsea,3,1,14\n", 39
    )
    mismatch_db = FakeDb([_match()])
    mismatch = import_fixtures(mismatch_db, {39: fixture})
    assert not mismatch_db.updates
    assert mismatch["leagues"]["E0"]["score_mismatch"] == 1

    ambiguous_db = FakeDb([_match(), _match(id=101)])
    ambiguous = import_fixtures(ambiguous_db, {39: parse_csv(
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,HS\n"
        "12/09/26,Arsenal,Chelsea,2,1,14\n", 39
    )})
    assert not ambiguous_db.updates
    assert ambiguous["leagues"]["E0"]["ambiguous"] == 1


def test_missing_columns_and_blank_cells_are_ignored() -> None:
    fixtures = parse_csv(
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,HS,HC\n"
        "12/09/26,Arsenal,Chelsea,2,1,,\n", 39
    )
    assert len(fixtures) == 1
    assert fixtures[0].metrics == {}
    db = FakeDb([_match()])
    report = import_fixtures(db, {39: fixtures}, dry_run=True)
    assert not db.updates
    assert report["leagues"]["E0"]["matched"] == 1
    assert "home_shots_source" not in db.match_columns


def test_full_year_csv_dates_are_supported() -> None:
    fixtures = parse_csv(
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,HS\n"
        "2026-09-12,Arsenal,Chelsea,2,1,14\n", 39
    )
    assert fixtures[0].match_date.isoformat() == "2026-09-12"


def test_unplayed_rows_are_excluded_and_feed_aliases_are_exact() -> None:
    fixtures = parse_csv(
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,HS\n"
        "12/09/26,Hull,Man United,,,\n"
        "13/09/26,Hull,Man United,2,1,14\n", 39
    )
    assert len(fixtures) == 1
    assert teams_match("Hull", "Hull City")
    assert teams_match("Man United", "Manchester United")
    assert not teams_match("Man United", "Manchester City")
    assert teams_match("Ath Bilbao", "Athletic Club")
    assert teams_match("Roma", "AS Roma")
    assert teams_match("Clermont", "Clermont Foot")
    assert teams_match("Red Star", "Red Star FC 93")
    assert teams_match("Amed", "Amedspor")
    assert teams_match("Amed", "Amed Sportif Faaliyetler")
    assert teams_match("Genclerbirligi", "Gençlerbirliği S.K.")
    assert teams_match("Buyuksehyr", "Başakşehir")
    assert teams_match("Oud-Heverlee Leuven", "OH Leuven")
