"""Import recent Turkish 1. Lig and 2. Lig results from TFF's public pages."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import requests

from config.leagues import LEAGUES_BY_ID
from config.settings import get_settings
from data_pipeline.fetch_iddaa_odds import normalize_team, team_names_match
from db.db_client import SupabaseRestClient

ISTANBUL = ZoneInfo("Europe/Istanbul")
TEAM_ID_BASE = 1_500_000_000
TEAM_ID_RANGE = 500_000_000
TFF_MATCH_ID_BASE = 1_900_000_000
MAX_RECENT_ROUNDS = 6
REQUEST_TIMEOUT_SECONDS = 20
TFF_PAGES = {
    204: "https://www.tff.org/Default.aspx?pageID=142",
    205: "https://www.tff.org/Default.aspx?pageID=976",
}
ROUND_RE = re.compile(r"\b(\d{1,2})\s*\.\s*Hafta\b", re.IGNORECASE)
LINK_RE = re.compile(
    r"<a\b[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
    re.IGNORECASE | re.DOTALL,
)
TAG_RE = re.compile(r"<[^>]+>")
SCORE_RE = re.compile(r"^\s*(\d{1,2})\s*-\s*(\d{1,2})\s*$")
MATCH_DATE_RE = re.compile(r"\b(\d{1,2}[./]\d{1,2}[./]\d{4})\s*-\s*(\d{1,2}:\d{2})\b")


@dataclass(frozen=True, slots=True)
class TffMatch:
    league_id: int
    tff_id: int
    round_number: int
    home_name: str
    away_name: str
    home_score: int
    away_score: int

    @property
    def match_id(self) -> int:
        return TFF_MATCH_ID_BASE + self.tff_id


def _plain_text(value: str) -> str:
    return " ".join(html.unescape(TAG_RE.sub(" ", value)).split())


def parse_results_page(content: bytes, league_id: int) -> list[TffMatch]:
    """Parse completed match rows and round numbers from a TFF league page."""
    page = content.decode("cp1254", errors="replace")
    current_round: int | None = None
    matches: dict[int, TffMatch] = {}
    for row in re.findall(r"<tr\b.*?</tr>", page, re.IGNORECASE | re.DOTALL):
        row_text = _plain_text(row)
        round_match = ROUND_RE.search(row_text)
        if round_match:
            current_round = int(round_match.group(1))

        links = LINK_RE.findall(row)
        if current_round is None or not links:
            continue
        match_link: tuple[int, str] | None = None
        for href, label_html in links:
            match_id = re.search(r"(?:\?|&)macId=(\d+)", html.unescape(href), re.IGNORECASE)
            score = SCORE_RE.fullmatch(_plain_text(label_html))
            if match_id and score:
                match_link = (int(match_id.group(1)), _plain_text(label_html))
                break
        if match_link is None:
            continue
        team_links = [
            _plain_text(label_html)
            for href, label_html in links
            if "kulupid=" in html.unescape(href).casefold()
        ]
        if len(team_links) < 2:
            continue
        score_match = SCORE_RE.fullmatch(match_link[1])
        if score_match is None:
            continue
        matches[match_link[0]] = TffMatch(
            league_id=league_id,
            tff_id=match_link[0],
            round_number=current_round,
            home_name=team_links[0],
            away_name=team_links[1],
            home_score=int(score_match.group(1)),
            away_score=int(score_match.group(2)),
        )
    if not matches:
        raise RuntimeError(f"No completed TFF matches parsed for league {league_id}")
    latest_round = max(match.round_number for match in matches.values())
    return sorted(
        (
            match
            for match in matches.values()
            if match.round_number >= latest_round - MAX_RECENT_ROUNDS + 1
        ),
        key=lambda match: (match.round_number, match.tff_id),
    )


def _request(session: requests.Session, url: str) -> bytes:
    error: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            error = exc
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"TFF request failed for {url}: {error}")


def _match_datetime(session: requests.Session, tff_id: int) -> datetime:
    for page_id in (528, 29):
        url = f"https://www.tff.org/Default.aspx?pageID={page_id}&macId={tff_id}"
        page = _request(session, url).decode("cp1254", errors="replace")
        match = MATCH_DATE_RE.search(_plain_text(page)) or MATCH_DATE_RE.search(page)
        if match is None:
            continue
        date_text = match.group(1)
        date_format = "%d.%m.%Y" if "." in date_text else "%m/%d/%Y"
        kickoff = datetime.strptime(
            f"{date_text} {match.group(2)}", f"{date_format} %H:%M"
        )
        return kickoff.replace(tzinfo=ISTANBUL)
    raise RuntimeError(f"TFF match {tff_id} has no published kickoff date")


def _team_id(
    name: str,
    league_id: int,
    teams_by_id: dict[int, dict[str, Any]],
    occupied_ids: set[int],
) -> tuple[int, dict[str, Any] | None]:
    candidates = [
        team
        for team in teams_by_id.values()
        if team_names_match(name, str(team.get("name") or ""))
    ]
    exact_same_league = [
        team
        for team in candidates
        if normalize_team(name) == normalize_team(str(team.get("name") or ""))
        and int(team.get("league_id") or 0) == league_id
    ]
    if exact_same_league:
        chosen = min(exact_same_league, key=lambda team: int(team["id"]))
        return int(chosen["id"]), None
    established = [team for team in candidates if int(team["id"]) < TEAM_ID_BASE]
    if len(established) == 1:
        return int(established[0]["id"]), None
    same_league = [team for team in candidates if int(team.get("league_id") or 0) == league_id]
    if len(same_league) == 1:
        return int(same_league[0]["id"]), None
    if len(candidates) == 1:
        return int(candidates[0]["id"]), None

    normalized = normalize_team(name)
    for suffix in range(100):
        digest = hashlib.sha256(
            f"tff:{league_id}:{normalized}:{suffix}".encode("utf-8")
        ).digest()
        candidate_id = TEAM_ID_BASE + int.from_bytes(digest[:8], "big") % TEAM_ID_RANGE
        if candidate_id not in occupied_ids:
            occupied_ids.add(candidate_id)
            row = {
                "id": candidate_id,
                "name": name,
                "league_id": league_id,
                "logo_url": None,
            }
            teams_by_id[candidate_id] = row
            return candidate_id, row
    raise RuntimeError(f"Could not allocate a stable team ID for {name!r}")


def sync_tff_recent_results(
    db: SupabaseRestClient,
    *,
    session: requests.Session | None = None,
    dry_run: bool = False,
    refresh_dates: bool = False,
) -> dict[str, Any]:
    http = session or requests.Session()
    http.headers.update({"Accept": "text/html", "User-Agent": "mac-analiz-app/1.0"})
    matches = [
        match
        for league_id, url in TFF_PAGES.items()
        for match in parse_results_page(_request(http, url), league_id)
    ]
    ids = [match.match_id for match in matches]
    existing_tff_rows: dict[int, dict[str, Any]] = {}
    for offset in range(0, len(ids), 100):
        chunk = ids[offset : offset + 100]
        if chunk:
            rows = db.select_all(
                "matches",
                columns="id,match_date",
                filters={"id": f"in.({','.join(map(str, chunk))})"},
            )
            existing_tff_rows.update({int(row["id"]): row for row in rows})

    teams = db.select_all("teams", columns="id,name,league_id", order="id.asc")
    teams_by_id = {int(team["id"]): team for team in teams}
    occupied_team_ids = set(teams_by_id)
    team_rows: dict[int, dict[str, Any]] = {}
    prepared: list[tuple[TffMatch, int, int, datetime]] = []
    missing_matches: dict[int, TffMatch] = {}
    kickoff_by_id = {
        match_id: datetime.fromisoformat(
            str(row["match_date"]).replace("Z", "+00:00")
        )
        for match_id, row in existing_tff_rows.items()
        if row.get("match_date")
    }
    new_matches = [
        match
        for match in matches
        if refresh_dates or match.match_id not in kickoff_by_id
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        future_ids = {
            pool.submit(_match_datetime, http, match.tff_id): match.match_id
            for match in new_matches
        }
        for future in as_completed(future_ids):
            match_id = future_ids[future]
            try:
                kickoff_by_id[match_id] = future.result()
            except RuntimeError:
                missing_matches[match_id] = next(
                    match for match in new_matches if match.match_id == match_id
                )
    round_kickoffs: dict[tuple[int, int], list[datetime]] = defaultdict(list)
    for match in matches:
        kickoff = kickoff_by_id.get(match.match_id)
        if kickoff is not None:
            round_kickoffs[(match.league_id, match.round_number)].append(kickoff)
    for match_id, match in missing_matches.items():
        same_round = round_kickoffs.get((match.league_id, match.round_number), [])
        if same_round:
            ordered = sorted(same_round)
            kickoff_by_id[match_id] = ordered[len(ordered) // 2]
            continue
        neighbors = [
            (round_number, values)
            for (league_id, round_number), values in round_kickoffs.items()
            if league_id == match.league_id
        ]
        lower = [item for item in neighbors if item[0] < match.round_number]
        upper = [item for item in neighbors if item[0] > match.round_number]
        if lower and upper:
            previous = max(lower, key=lambda item: item[0])
            following = min(upper, key=lambda item: item[0])
            kickoff_by_id[match_id] = (
                max(previous[1]) + (min(following[1]) - max(previous[1])) / 2
            )
        elif lower:
            latest = max(lower, key=lambda item: item[0])
            kickoff_by_id[match_id] = max(latest[1]) + timedelta(
                days=7 * (match.round_number - latest[0])
            )
        elif upper:
            earliest = min(upper, key=lambda item: item[0])
            kickoff_by_id[match_id] = min(earliest[1]) - timedelta(
                days=7 * (earliest[0] - match.round_number)
            )
    for match in matches:
        kickoff = kickoff_by_id.get(match.match_id)
        if kickoff is None:
            continue
        home_id, new_home = _team_id(match.home_name, match.league_id, teams_by_id, occupied_team_ids)
        away_id, new_away = _team_id(match.away_name, match.league_id, teams_by_id, occupied_team_ids)
        if new_home:
            team_rows[int(new_home["id"])] = new_home
        if new_away:
            team_rows[int(new_away["id"])] = new_away
        prepared.append((match, home_id, away_id, kickoff))

    if dry_run:
        return {
            "source": "tff.org",
            "dry_run": True,
            "matches_in_scope": len(prepared),
            "matches_already_imported": len(existing_tff_rows),
            "matches_skipped_without_kickoff": len(matches) - len(kickoff_by_id),
            "new_team_rows": len(team_rows),
            "sample": [
                {
                    "league_id": match.league_id,
                    "kickoff": kickoff.isoformat(),
                    "home": match.home_name,
                    "score": f"{match.home_score}-{match.away_score}",
                    "away": match.away_name,
                }
                for match, _, _, kickoff in prepared[:8]
            ],
        }

    start = min(item[3] for item in prepared) - timedelta(hours=6)
    end = max(item[3] for item in prepared) + timedelta(hours=6)
    existing_rows = db.select_all(
        "matches",
        columns="id,league_id,home_team_id,away_team_id,match_date,status,home_score,away_score",
        filters={
            "league_id": "in.(204,205)",
            "and": f"(match_date.gte.{start.isoformat()},match_date.lte.{end.isoformat()})",
        },
        order="match_date.asc,id.asc",
    )
    for row in existing_rows:
        teams_by_id.setdefault(
            int(row["home_team_id"]),
            {"id": int(row["home_team_id"]), "name": "", "league_id": int(row["league_id"])},
        )
        teams_by_id.setdefault(
            int(row["away_team_id"]),
            {"id": int(row["away_team_id"]), "name": "", "league_id": int(row["league_id"])},
        )

    fixture_rows: list[dict[str, Any]] = []
    updates: dict[int, dict[str, Any]] = {}
    for match, home_id, away_id, kickoff in prepared:
        neighbors = [
            row
            for row in existing_rows
            if int(row["league_id"]) == match.league_id
            and abs(
                (
                    datetime.fromisoformat(str(row["match_date"]).replace("Z", "+00:00")).astimezone(timezone.utc)
                    - kickoff.astimezone(timezone.utc)
                ).total_seconds()
            ) <= 6 * 3600
            and team_names_match(
                match.home_name,
                str(teams_by_id.get(int(row["home_team_id"]), {}).get("name") or ""),
            )
            and team_names_match(
                match.away_name,
                str(teams_by_id.get(int(row["away_team_id"]), {}).get("name") or ""),
            )
        ]
        if len(neighbors) == 1:
            existing = neighbors[0]
            update = {
                "home_team_id": home_id,
                "away_team_id": away_id,
                "match_date": kickoff.isoformat(),
                "status": "finished",
                "home_score": match.home_score,
                "away_score": match.away_score,
            }
            if any(existing.get(key) != value for key, value in update.items()):
                updates[int(existing["id"])] = update
            continue
        fixture_rows.append({
            "id": match.match_id,
            "league_id": match.league_id,
            "season": LEAGUES_BY_ID[match.league_id].season,
            "home_team_id": home_id,
            "away_team_id": away_id,
            "match_date": kickoff.isoformat(),
            "status": "finished",
            "home_score": match.home_score,
            "away_score": match.away_score,
        })

    league_rows = [
        {
            "id": league_id,
            "name": LEAGUES_BY_ID[league_id].name,
            "country": LEAGUES_BY_ID[league_id].country,
            "season": LEAGUES_BY_ID[league_id].season,
            "is_active": True,
        }
        for league_id in TFF_PAGES
    ]
    db.upsert("leagues", league_rows, on_conflict="id")
    if team_rows:
        db.upsert("teams", list(team_rows.values()), on_conflict="id")
    if fixture_rows:
        db.upsert("matches", fixture_rows, on_conflict="id")
    for match_id, values in updates.items():
        db.update("matches", values, filters={"id": f"eq.{match_id}"})
    return {
        "source": "tff.org",
        "dry_run": False,
        "matches_in_scope": len(prepared),
        "matches_skipped_without_kickoff": len(matches) - len(kickoff_by_id),
        "matches_inserted": len(fixture_rows),
        "existing_matches_updated": len(updates),
        "new_team_rows": len(team_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--refresh-dates", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    db = SupabaseRestClient(settings.supabase_url, settings.supabase_service_role_key)
    print(
        json.dumps(
            sync_tff_recent_results(
                db, dry_run=args.dry_run, refresh_dates=args.refresh_dates
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
