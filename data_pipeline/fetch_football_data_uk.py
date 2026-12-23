"""Fill missing finished-match statistics from Football-Data.co.uk CSVs."""

from __future__ import annotations

import argparse
import csv
import io
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config.leagues import LEAGUES_BY_ID
from config.settings import get_supabase_admin_settings
from data_pipeline.fetch_iddaa_odds import TEAM_ALIASES, normalize_team
from db.db_client import SupabaseRestClient

LEAGUE_CODES: dict[int, str] = {
    39: "E0", 40: "E1", 140: "SP1", 141: "SP2", 135: "I1", 136: "I2",
    78: "D1", 61: "F1", 62: "F2", 203: "T1", 94: "P1", 88: "N1",
    144: "B1", 179: "SC0", 197: "G1",
}
LEAGUE_TIMEZONES: dict[str, ZoneInfo] = {
    "E0": ZoneInfo("Europe/London"), "E1": ZoneInfo("Europe/London"),
    "SP1": ZoneInfo("Europe/Madrid"), "SP2": ZoneInfo("Europe/Madrid"),
    "I1": ZoneInfo("Europe/Rome"), "I2": ZoneInfo("Europe/Rome"),
    "D1": ZoneInfo("Europe/Berlin"), "F1": ZoneInfo("Europe/Paris"),
    "F2": ZoneInfo("Europe/Paris"), "T1": ZoneInfo("Europe/Istanbul"),
    "P1": ZoneInfo("Europe/Lisbon"), "N1": ZoneInfo("Europe/Amsterdam"),
    "B1": ZoneInfo("Europe/Brussels"), "SC0": ZoneInfo("Europe/London"),
    "G1": ZoneInfo("Europe/Athens"),
}
METRIC_COLUMNS = {
    "HTHG": "home_halftime_score", "HTAG": "away_halftime_score",
    "HS": "home_shots", "AS": "away_shots",
    "HST": "home_shots_on_target", "AST": "away_shots_on_target",
    "HC": "home_corners", "AC": "away_corners",
}
SOURCE_NAME = "football-data.co.uk"
BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
FOOTBALL_DATA_TEAM_ALIASES: dict[str, tuple[str, ...]] = {
    "hull city": ("hull",),
    "stoke city": ("stoke",),
    "manchester united": ("man utd", "man united"),
    "manchester city": ("man city",),
    "nottingham forest": ("nott'm forest", "nottm forest"),
    "tottenham hotspur": ("tottenham", "spurs"),
    "west ham united": ("west ham",),
    "brighton and hove albion": ("brighton",),
    "leicester city": ("leicester",),
    "ipswich town": ("ipswich",),
    "ac milan": ("milan",),
    "internazionale": ("inter", "inter milan"),
    "hellas verona": ("verona",),
    "bayer leverkusen": ("leverkusen",),
    "borussia dortmund": ("dortmund", "b dortmund"),
    "borussia monchengladbach": ("gladbach", "m gladbach"),
    "atletico madrid": ("ath madrid", "atletico de madrid"),
    "paris saint germain": ("psg", "paris sg"),
    "stade brestois 29": ("brest",),
    "eintracht frankfurt": ("ein frankfurt",),
    "aek athens fc": ("aek",),
    "lr vicenza virtus": ("vicenza", "vicenza virtus"),
    "nec nijmegen": ("nijmegen",),
    "fortuna sittard": ("for sittard", "sittard"),
    "ado den haag": ("den haag",),
    "sporting cp": ("sp lisbon", "sporting lisbon"),
    "vitoria guimaraes": ("guimaraes",),
    "dundee united": ("dundee utd",),
    "espanyol": ("espanol", "rcd espanyol"),
    "deportivo la coruna": ("la coruna",),
    "real sociedad": ("sociedad",),
    "real betis": ("betis",),
    "celta vigo": ("celta",),
    "sporting gijon": ("sp gijon",),
    "real sociedad ii": ("sociedad b", "real sociedad b"),
    "fc andorra": ("andorra",),
    "ad ceuta fc": ("ceuta",),
    "kaa gent": ("gent",),
    "kv mechelen": ("mechelen",),
    "union saint gilloise": ("st gilloise", "royale union saint gilloise"),
    "o h leuven": ("oud heverlee leuven", "oh leuven"),
    "sk beveren": ("beveren",),
    "standard liege": ("standard", "standard de liege"),
    "zulte waregem": ("waregem", "sv zulte waregem"),
    "royal antwerp": ("antwerp",),
    "clermont foot": ("clermont",),
    "red star fc 93": ("red star", "red star fc"),
    "athletic club": ("ath bilbao", "athletic bilbao"),
    "as roma": ("roma",),
    "amed": ("amedspor", "amed sportif faaliyetler"),
    "goztepe": ("goztep",),
    "basaksehir": (
        "buyuksehyr", "istanbul basaksehir", "istanbul buyuksehir belediyespor",
    ),
    "genclerbirligi": ("genclerbirligi s", "genclerbirligi sk"),
}


def _build_team_alias_index() -> dict[str, str]:
    """Merge shared explicit alias groups so one club has one stable key."""
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for alias_map in (TEAM_ALIASES, FOOTBALL_DATA_TEAM_ALIASES):
        for canonical, aliases in alias_map.items():
            names = {normalize_team(canonical), *(normalize_team(alias) for alias in aliases)}
            names.discard("")
            if names:
                first = next(iter(names))
                for name in names:
                    union(first, name)
    return {value: find(value) for value in tuple(parent)}


TEAM_ALIAS_INDEX = _build_team_alias_index()


@dataclass(frozen=True)
class CsvFixture:
    league_id: int
    match_date: date
    home_team: str
    away_team: str
    home_score: int | None
    away_score: int | None
    metrics: dict[str, int]


def _alias_key(value: str) -> str:
    """Return a deterministic alias-group key; no fuzzy matching is used."""
    normalized = normalize_team(value)
    return TEAM_ALIAS_INDEX.get(normalized, normalized)


def teams_match(left: str, right: str) -> bool:
    left_key, right_key = _alias_key(left), _alias_key(right)
    return bool(left_key and left_key == right_key)


def _integer(value: object) -> int | None:
    if value is None or not str(value).strip():
        return None
    try:
        parsed = float(str(value).strip())
    except ValueError:
        return None
    if not parsed.is_integer() or parsed < 0:
        return None
    return int(parsed)


def parse_csv(text: str, league_id: int) -> list[CsvFixture]:
    fixtures: list[CsvFixture] = []
    for row in csv.DictReader(io.StringIO(text)):
        raw_date = (row.get("Date") or "").strip()
        match_date = None
        for fmt in ("%d/%m/%y", "%d/%m/%Y", "%Y-%m-%d"):
            try:
                match_date = datetime.strptime(raw_date, fmt).date()
                break
            except ValueError:
                continue
        if match_date is None:
            continue
        home_team = (row.get("HomeTeam") or "").strip()
        away_team = (row.get("AwayTeam") or "").strip()
        if not home_team or not away_team:
            continue
        home_score = _integer(row.get("FTHG"))
        away_score = _integer(row.get("FTAG"))
        if home_score is None or away_score is None:
            continue
        metrics = {
            column: value
            for csv_column, column in METRIC_COLUMNS.items()
            if (value := _integer(row.get(csv_column))) is not None
        }
        fixtures.append(CsvFixture(
            league_id=league_id,
            match_date=match_date,
            home_team=home_team,
            away_team=away_team,
            home_score=home_score,
            away_score=away_score,
            metrics=metrics,
        ))
    return fixtures


def _build_session() -> requests.Session:
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        status=4,
        backoff_factor=0.75,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_csv(session: requests.Session, league_id: int, season: int) -> str:
    league_code = LEAGUE_CODES[league_id]
    season_code = f"{season % 100:02d}{(season + 1) % 100:02d}"
    response = session.get(
        BASE_URL.format(season=season_code, league=league_code),
        timeout=(10, 45),
        headers={"User-Agent": "mac-analiz-app/1.0"},
    )
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "latin-1"
    return response.text


def _match_local_date(value: object, league_id: int) -> date | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(LEAGUE_TIMEZONES[LEAGUE_CODES[league_id]]).date()


def _prepare_teams(db: SupabaseRestClient, matches: list[dict[str, Any]]) -> None:
    ids = sorted({int(row[key]) for row in matches for key in ("home_team_id", "away_team_id")})
    if not ids:
        return
    teams = db.select_all(
        "teams", columns="id,name", filters={"id": f"in.({','.join(map(str, ids))})"}
    )
    names = {int(row["id"]): str(row["name"]) for row in teams}
    for match in matches:
        match["home_team"] = names.get(int(match["home_team_id"]), "")
        match["away_team"] = names.get(int(match["away_team_id"]), "")


def import_fixtures(
    db: SupabaseRestClient,
    fixtures_by_league: dict[int, list[CsvFixture]],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    league_ids = sorted(fixtures_by_league)
    columns = [
        "id", "league_id", "home_team_id", "away_team_id", "match_date", "status",
        "home_score", "away_score", *METRIC_COLUMNS.values(),
    ]
    if not dry_run:
        columns.extend(f"{column}_source" for column in METRIC_COLUMNS.values())
    matches = db.select_all(
        "matches",
        columns=",".join(columns),
        filters={
            "status": "eq.finished",
            "league_id": f"in.({','.join(map(str, league_ids))})",
        },
        order="match_date.asc,id.asc",
    )
    _prepare_teams(db, matches)
    by_league: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for match in matches:
        by_league[int(match["league_id"])].append(match)

    report: dict[str, Any] = {"dry_run": dry_run, "leagues": {}}
    for league_id, csv_fixtures in fixtures_by_league.items():
        counters: Counter[str] = Counter()
        league_matches = by_league.get(league_id, [])
        for fixture in csv_fixtures:
            counters["csv_fixtures"] += 1
            candidates = [
                match for match in league_matches
                if _match_local_date(match.get("match_date"), league_id) == fixture.match_date
                and teams_match(fixture.home_team, str(match.get("home_team", "")))
                and teams_match(fixture.away_team, str(match.get("away_team", "")))
            ]
            if not candidates:
                counters["unmatched"] += 1
                print(f"UNMATCHED league={LEAGUE_CODES[league_id]} date={fixture.match_date} {fixture.home_team} - {fixture.away_team}")
                continue
            if len(candidates) != 1:
                counters["ambiguous"] += 1
                print(f"AMBIGUOUS league={LEAGUE_CODES[league_id]} date={fixture.match_date} {fixture.home_team} - {fixture.away_team} candidates={len(candidates)}")
                continue
            match = candidates[0]
            if fixture.home_score is None or fixture.away_score is None:
                counters["missing_score"] += 1
                continue
            if (
                _integer(match.get("home_score")) != fixture.home_score
                or _integer(match.get("away_score")) != fixture.away_score
            ):
                counters["score_mismatch"] += 1
                print(f"SCORE_MISMATCH id={match['id']} league={LEAGUE_CODES[league_id]} {fixture.home_team} - {fixture.away_team}")
                continue
            counters["matched"] += 1
            pending = {
                column: value for column, value in fixture.metrics.items()
                if match.get(column) is None
            }
            values: dict[str, Any] = {}
            filters: dict[str, str | int | float | bool] = {
                "id": f"eq.{match['id']}",
                "status": "eq.finished",
            }
            for column, value in pending.items():
                counters["fields_to_fill"] += 1
                print(f"FILL id={match['id']} league={LEAGUE_CODES[league_id]} {column}={value}")
                if dry_run:
                    continue
                values[column] = value
                filters[column] = "is.null"
                source_column = f"{column}_source"
                if match.get(source_column) is None:
                    values[source_column] = SOURCE_NAME
                    filters[source_column] = "is.null"
            if values and not dry_run:
                db.update("matches", values, filters=filters)
        total = counters["csv_fixtures"]
        counters["match_rate_percent"] = round(100 * counters["matched"] / total, 2) if total else 0
        report["leagues"][LEAGUE_CODES[league_id]] = dict(counters)
        print(
            f"LEAGUE {LEAGUE_CODES[league_id]}: matched={counters['matched']}/{total} "
            f"({counters['match_rate_percent']}%), fields_to_fill={counters['fields_to_fill']}, "
            f"unmatched={counters['unmatched']}, ambiguous={counters['ambiguous']}, "
            f"score_mismatch={counters['score_mismatch']}"
        )
    return report


def run_import(db: SupabaseRestClient, *, dry_run: bool = False) -> dict[str, Any]:
    session = _build_session()
    fixtures_by_league: dict[int, list[CsvFixture]] = {}
    failures: dict[str, str] = {}
    for league_id in LEAGUE_CODES:
        season = LEAGUES_BY_ID[league_id].season
        try:
            text = fetch_csv(session, league_id, season)
            fixtures_by_league[league_id] = parse_csv(text, league_id)
            print(f"CSV {LEAGUE_CODES[league_id]} season={season}: {len(fixtures_by_league[league_id])} rows")
            if text.strip() and not fixtures_by_league[league_id]:
                first_lines = text.splitlines()[:2]
                print(
                    f"CSV_PARSE_EMPTY league={LEAGUE_CODES[league_id]} "
                    f"chars={len(text)} preview={str(first_lines)[:180]}"
                )
        except (requests.RequestException, KeyError, ValueError) as error:
            failures[LEAGUE_CODES[league_id]] = f"{type(error).__name__}: {error}"
            print(f"CSV_FETCH_FAILED league={LEAGUE_CODES[league_id]} error={type(error).__name__}")
        time.sleep(0.1)
    if not fixtures_by_league:
        raise RuntimeError("No Football-Data.co.uk league CSVs could be loaded")
    report = import_fixtures(db, fixtures_by_league, dry_run=dry_run)
    report["csv_failures"] = failures
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print matches and fields without writing")
    args = parser.parse_args()
    settings = get_supabase_admin_settings()
    result = run_import(
        SupabaseRestClient(settings.supabase_url, settings.supabase_service_role_key),
        dry_run=args.dry_run,
    )
    print(f"SUMMARY {result}", flush=True)


if __name__ == "__main__":
    main()
