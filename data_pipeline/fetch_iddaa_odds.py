"""Import one Istanbul calendar day of IdDaa football markets."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import time
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from datetime import date, datetime, time as datetime_time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import requests

from config.leagues import TRACKED_LEAGUES
from config.settings import get_settings
from db.db_client import SupabaseRestClient

BASE_URL = "https://sportsbookv2.iddaa.com/sportsbook"
ISTANBUL = ZoneInfo("Europe/Istanbul")
LOG = logging.getLogger("iddaa_odds")
MAX_UNMATCHED_SHARE = 0.5

# IdDaa exposes the corresponding API-Football ID in `cref` for most leagues.
IDDAA_COMPETITION_REFS: dict[int, int] = {
    39: 1,
    140: 36,
    135: 33,
    136: 34,  # Italian Serie B
    # IdDaa catalogue currently identifies Germany Bundesliga as cref 42.
    78: 42,
    61: 4,
    40: 2,
    94: 52,
    71: 83,
    203: 62,
    88: 39,
    253: 18,
    144: 38,
    307: 3708,
    235: 53,
    128: 170677,
    # Lower divisions and Mexico are present in TRACKED_LEAGUES and in the
    # daily match screen. Include their IdDaa competitions so eligible events
    # are not silently skipped by the odds importer.
    262: 28,  # Liga MX: IdDaa Meksika Primera Ligi
    141: 37,  # Segunda División: IdDaa İspanya La Liga 2
    62: 19,  # Ligue 2: IdDaa Fransa Ligue 2
    179: 54,  # Scottish Premiership
    218: 29,  # Austrian Bundesliga
    197: 127,  # Greek Super League
    207: 1060,  # Switzerland Super League (current IdDaa catalogue reference)
    # Domestic cups verified in IdDaa's football competition catalogue.
    45: 56156,  # England FA Cup
    48: 17,  # England EFL Cup
    143: 150,  # Spain Copa del Rey
    137: 35,  # Italy Coppa Italia
    81: 43,  # Germany DFB-Pokal
    206: 63,  # Türkiye Kupası
    90: 121,  # Netherlands KNVB Beker
    147: 58091,  # Belgium Cup
}
# IdDaa's catalogue occasionally stops exposing API-Football refs in `cref`
# and instead publishes its own competition ID. Keep these explicit mappings
# tied to the current football catalogue; never infer a league from team names.
IDDAA_COMPETITION_IDS: dict[int, int] = {
    39: 43,  # English Premier League
    141: 123,  # Spanish Segunda División
    144: 148,  # Belgian Pro League
    94: 566,  # Portuguese Primeira Liga
    128: 49038,  # Argentine Primera LPF (current season)
    62: 614,  # French Ligue 2
    78: 45,  # German Bundesliga
    262: 37,  # Mexican Liga MX (Apertura)
    235: 62,  # Russian Premier League
    45: 56156,  # England FA Cup
    48: 151,  # England EFL Cup
    143: 622,  # Spain Copa del Rey
    137: 605,  # Italy Coppa Italia
    81: 130,  # Germany DFB-Pokal
    206: 1983,  # Türkiye Kupası
    90: 1862,  # Netherlands KNVB Beker
    147: 58091,  # Belgium Cup
    96: 1904,  # Taça de Portugal (Portekiz Kupası, football)
}
REQUIRED_IDDAA_LEAGUES = set(IDDAA_COMPETITION_REFS) | {3, 848}


def normalize(value: str) -> str:
    # NFKD does not decompose several Latin letters used in European club
    # names (ø, æ, ł), so translate them before removing combining marks.
    value = value.casefold().translate(str.maketrans({
        "æ": "ae", "ø": "o", "ł": "l", "ß": "ss", "đ": "d", "ı": "i",
        "ð": "d", "þ": "th",
    }))
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


TEAM_SUFFIXES = {
    "fc", "cf", "sc", "ac", "afc", "club", "football", "futebol",
    "fbpa", "esporte", "clube", "de", "do", "da", "the", "rb", "sv",
    "sp", "mg", "ba", "rs", "sa", "k", "fk",
}


_YOUTH_LABEL = re.compile(r"\b(?:under|u) ?(1[0-9]|2[0-3])\b")


def normalize_team(value: str) -> str:
    """Remove diacritics and common club suffixes while keeping core name."""
    tokens = _YOUTH_LABEL.sub(r"u\1", normalize(value)).split()
    tokens = [token for token in tokens if token not in TEAM_SUFFIXES]
    return " ".join(tokens)


def same_age_group(left_norm: str, right_norm: str) -> bool:
    """Keep senior and youth sides distinct even for approximate name matches."""
    return _YOUTH_LABEL.findall(left_norm) == _YOUTH_LABEL.findall(right_norm)


TEAM_ALIASES: dict[str, tuple[str, ...]] = {
    "independiente rivadavia": (
        "independ. rivadavia",
        "ind. mendoza",
        "independiente mendoza",
        "independ. mendoza",
    ),
    "queens park rangers": ("qpr",),
    "ipswich town": ("ipswich",),
    "swansea city": ("swansea",),
    "sheffield united": ("sheffield utd",),
    "derby county": ("derby",),
    "lincoln": ("lincoln city",),
    "cardiff": ("cardiff city",),
    "birmingham": ("birmingham city",),
    "rb leipzig": ("leipzig",),
    "pec zwolle": ("zwolle",),
    "fsv mainz 05": ("mainz",),
    "real sociedad ii": ("real sociedad b",),
    "racing santander": ("santander",),
    "vitoria": ("vitoria ba",),
    "atletico paranaense": ("paranaense",),
    "botafogo": ("botafogo rj",),
    "rubin": ("rubin kazan",),
    "lanus": ("ath lanus", "atletico lanus"),
    "1 fc koln": ("koln", "koln fc"),
    "saint etienne": ("st etienne",),
    "rayo vallecano": ("vallecano",),
    "baltika": ("fc baltika kaliningrad",),
    "west brom": ("west bromwich", "west bromwich albion"),
    "amed": ("amed sportif faaliyetler",),
    "hamburger sv": ("hamburg",),
    "sc paderborn 07": ("paderborn",),
    "cf montreal": ("montreal impact", "montreal"),
    "norwich": ("norwich city",),
    "blackburn": ("blackburn rovers",),
    "celtic": ("glasgow celtic",),
    "dinamo moskva": ("dinamo moskova", "dinamo moscow", "dynamo", "dynamo moscow"),
    "akron": ("akron tolyatti",),
    "oviedo": ("real oviedo",),
    "celta de vigo ii": ("celta vigo b", "celta b"),
    "levadiakos": ("levadeiakos", "apo levadeiakos"),
    "tsv hartberg": ("hartberg",),
    "wolfsberger ac": ("wolfsberg", "wolfsberger"),
    "iraklis 1908": ("iraklis", "pot iraklis"),
    "kifisia": ("ae kifisia", "ae kifisia fc"),
    "rapid vienna": ("rapid wien",),
    "austria lustenau": ("aus lustenau",),
    "wsg wattens": ("wsg tirol", "tirol"),
    "kvc westerlo": ("westerlo",),
    "lommel united": ("lommel sk",),
    "mantova": ("mantova 1911",),
    "avellino": ("as avellino 1912",),
    "arezzo": ("us arezzo", "ss arezzo"),
    "catanzaro": ("us catanzaro 1929",),
    "defensa y justicia": ("df justicia", "defensa justicia"),
    "talleres cordoba": ("talleres",),
    "rodez": ("rodez af", "rodez aveyron football"),
    "gremio": ("gremio fbpa", "gremio foot ball porto alegrense"),
    "fluminense": ("fluminense fc",),
    "santos": ("santos fc",),
    "remo": ("clube do remo", "remo pa"),
    "bragantino": ("rb bragantino", "bragantino sp", "red bull bragantino"),
    "bahia": ("bahia ba", "ec bahia"),
    "al ahli jeddah": ("ahli saudi", "al ahli saudi", "al ahli", "al-ahli jeddah"),
    "al fayha": ("al fayha fc", "al-fayha"),
    "bayern munich": ("bayern munich k", "bayern munich women", "bayern munich (k)", "bayern munchen", "bayern munih"),
    "vfb stuttgart": ("vfb stuttgart k", "vfb stuttgart (k)", "stuttgart"),
    "estudiantes plata": ("estudiantes de la plata", "estudiantes l p", "estudiantes lp"),
    "rodina moskva": ("rodina moscow",),
    "al diriyah": ("al draih", "al diraiyah", "al diriyah fc"),
    "wolves": ("wolverhampton", "wolverhampton wanderers", "wolverhampton wanderers fc"),
    "porto": ("fc porto", "porto fc"),
    "psv eindhoven": ("psv", "psv eindhoven fc"),
    "slavia prague": ("slavia praha", "slavia prag"),
    "borussia dortmund": ("b dortmund", "b dortmund u19", "borussia dortmund u19"),
    "sabah fa": ("sabah",),
    "lens": ("rc lens",),
    "brugge": ("club brugge", "club brugge kv", "brugge kv"),
    "sporting lisbon": ("sporting lizbon",),
    "lask": ("lask linz",),
    "como": ("como 1907",),
    "athletic club": ("athletic bilbao", "athletic club bilbao"),
    # API-Football and IdDaa spell these Mexican clubs differently.
    "pumas unam": (
        "unam pumas", "u n a m pumas", "universidad nacional", "u.n.a.m. pumas"
    ),
    "toluca": ("deportivo toluca", "deportivo toluca fc"),
    "kairat almaty": ("k almaty",),
    "kuopion": ("kups", "kups kuopio"),
    "kauno zalgiris": ("zalgiris kaunas", "zalgiris kauno"),
    "crvena zvezda": ("kizil yildiz", "red star belgrade", "red star"),
    "jagiellonia": ("jagiellonia bialystok",),
    "ferencvarosi": ("ferencvaros", "ferencvarosi tc"),
    "viktoria plzen": ("plzen",),
    "omonia nicosia": ("omonia",),
    "olympiacos": (
        "olympiakos", "olympiakos piraeus", "olympiacos piraeus"
    ),
    "sparta prague": ("sparta prag", "sparta praha"),
    "ararat armenia": ("ararat", "ararat-armenia"),
    "marseille": ("marsilya",),
    "celje": ("nk celje",),
    "aarhus": ("agf aarhus",),
    "gent": ("kaa gent",),
    "union saint gilloise": ("union st gilloise", "union saint-gilloise"),
    "ofi crete": ("ofi",),
    "bayer leverkusen": ("b leverkusen",),
    "universitatea craiova": ("un craiova",),
    "mjallby": ("mjallby aif",),
    "jablonec": ("fk jablonec",),
    "heart of midlothian": ("hearts",),
    "st truiden": ("st truidense", "sint truiden", "sint truidense"),
    "hoffenheim": ("1899 hoffenheim",),
    "copenhagen": ("kobenhavn", "kopenhag", "fc copenhagen"),
    "cska sofia": ("cska sofya",),
    "levski sofia": ("levski sofya",),
    "salzburg": ("red bull salzburg",),
    "newells old boys": ("new old boys", "newell's old boys", "newells"),
    "newcastle": ("newcastle united",),
    "st louis city": ("saint louis city", "st louis city sc", "saint louis city sc"),
    "sporting gijon": ("s gijon", "sporting de gijon", "sporting gijon",),
    "sabadell": ("ce sabadell fc",),
    "nacional": ("n madeira", "nacional madeira", "nacional da madeira", "cd nacional"),
    "estac troyes": ("troyes", "est troyes", "es troyes"),
    "genk": ("krc genk",),
    "rostov": ("fc rostov", "fk rostov"),
    "lokomotiv": ("lokomotiv moskova", "lokomotiv moscow"),
    "aldosivi": ("ca aldosivi",),
    "belgrano cordoba": ("belgrano", "ca belgrano"),
    "rosario central": ("rosario c",),
    "huracan": ("ca huracan", "club atletico huracan"),
    "tigres uanl": ("tigres", "tigres u.a.n.l."),
    "kalamata": ("pae ps kalamata",),
    "aris thessalonikis": ("aris", "aris fc",),
    "auxerre": ("aj auxerre",),
    "toulouse": ("toulouse fc",),
    "palermo": ("us palermo",),
    "carrarese": ("carrarese calcio", "carrarese calcio 1908"),
    "leeds": ("leeds united",),
    "sporting cp": (),
    "academico viseu": ("a de viseu", "academico de viseu"),
    "braga": ("sc braga", "sporting de braga"),
    "estoril": ("estoril praia",),
    "standard liege": ("standard liege", "standard de liege",),
    "volos nfc": ("volos", "volos fc"),
    "cska moscow": ("cska moskova", "cska moscou"),
    "spartak moscow": ("spartak moskova", "spartak moscou"),
    "eldense": ("club deportivo eldense", "cd eldense"),
    "la galaxy": ("los angeles galaxy",),
    "barracas central": ("barracas",),
    "estudiantes de rio cuarto": ("estudiantes rio cuarto",),
    "central cordoba de santiago": ("c cordoba", "central cordoba"),
    "boulogne": ("us boulogne", "boulogne sur mer"),
    "keciorengucu": ("ankara keciorengucu", "kectas ankara keciorengucu"),
    "sebat genclikspor": ("sebat spor kulubu", "sebat spor"),
}


def _team_alias_groups() -> tuple[frozenset[str], ...]:
    return tuple(
        frozenset({normalize_team(canonical), *(normalize_team(alias) for alias in aliases)})
        for canonical, aliases in TEAM_ALIASES.items()
    )


TEAM_ALIAS_GROUPS = _team_alias_groups()
CONTEXTUAL_NAME_SIMILARITY_THRESHOLD = 0.82
CONTEXTUAL_KICKOFF_TOLERANCE = timedelta(minutes=30)


def team_names_match(left: str, right: str) -> bool:
    left_norm, right_norm = normalize_team(left), normalize_team(right)
    if not left_norm or not right_norm:
        return False
    if left_norm == right_norm:
        return True
    if not same_age_group(left_norm, right_norm):
        return False
    for values in TEAM_ALIAS_GROUPS:
        if left_norm in values and right_norm in values:
            return True
    # Provider names can add a geographic suffix. Require the shorter name to
    # have at least two meaningful tokens so common short names cannot match
    # an unrelated club by accident.
    left_tokens, right_tokens = set(left_norm.split()), set(right_norm.split())
    if (
        min(len(left_tokens), len(right_tokens)) >= 2
        and (left_tokens <= right_tokens or right_tokens <= left_tokens)
    ):
        return True
    # Accept well-known abbreviations such as "S Martin SJ" against the full
    # app name, but require a high score and avoid matching a short token alone.
    if min(len(left_norm), len(right_norm)) < 6:
        return False
    score = SequenceMatcher(None, left_norm, right_norm).ratio()
    return score >= 0.92


def event_matches_fixture_order(
    event_home: str, event_away: str, fixture_home: str, fixture_away: str
) -> bool:
    """Require the provider's home/away orientation to match before storing odds."""
    return team_names_match(event_home, fixture_home) and team_names_match(
        event_away, fixture_away
    )


def contextual_team_name_match(provider_name: str, fixture_name: str) -> bool:
    """Allow a weak name signal only as part of a unique fixture-level match."""
    provider_norm, fixture_norm = normalize_team(provider_name), normalize_team(fixture_name)
    if not provider_norm or not fixture_norm:
        return False
    if not same_age_group(provider_norm, fixture_norm):
        return False
    provider_tokens, fixture_tokens = provider_norm.split(), fixture_norm.split()
    shorter, longer = sorted((provider_tokens, fixture_tokens), key=len)
    if (
        len(shorter) == 1
        and len(shorter[0]) >= 4
        and len(longer) > 1
        and longer[0] == shorter[0]
    ):
        return True
    if min(len(provider_norm), len(fixture_norm)) < 6:
        return False
    return SequenceMatcher(None, provider_norm, fixture_norm).ratio() >= CONTEXTUAL_NAME_SIMILARITY_THRESHOLD


def _collapse_exact_duplicate_fixtures(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse source duplicates when league, equivalent teams, and kickoff match."""
    if len(candidates) < 2:
        return candidates

    canonical = candidates[0]
    kickoff = datetime.fromisoformat(
        str(canonical["match_date"]).replace("Z", "+00:00")
    ).astimezone(timezone.utc)
    if not all(
        int(row["league_id"]) == int(canonical["league_id"])
        and datetime.fromisoformat(
            str(row["match_date"]).replace("Z", "+00:00")
        ).astimezone(timezone.utc) == kickoff
        and team_names_match(
            str(row.get("_home_name", "")), str(canonical.get("_home_name", ""))
        )
        and team_names_match(
            str(row.get("_away_name", "")), str(canonical.get("_away_name", ""))
        )
        for row in candidates
    ):
        return candidates

    canonical = min(candidates, key=lambda row: int(row["id"]))
    LOG.warning(
        "Collapsed %s identical fixture rows for odds matching; using match_id=%s",
        len(candidates),
        canonical["id"],
    )
    return [canonical]


def _request_json(session: requests.Session, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = session.get(f"{BASE_URL}/{path}", params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("isSuccess"):
        raise RuntimeError(f"IdDaa API rejected {path}")
    return payload


def market_labels(config: Any) -> dict[tuple[int, int], str]:
    """Map (sport type, market code) to IdDaa's displayed market category."""
    labels: dict[tuple[int, int], str] = {}
    groups = config.get("dmsg", {}) if isinstance(config, dict) else {}
    for group in groups.values() if isinstance(groups, dict) else []:
        name = group.get("n") if isinstance(group, dict) else None
        entries = group.get("m", []) if isinstance(group, dict) else []
        if not name:
            continue
        for entry in entries:
            try:
                sport_type, market_code = (int(part) for part in str(entry).split("_", 1))
            except (TypeError, ValueError):
                continue
            labels[(sport_type, market_code)] = str(name)
    return labels


def fetch_bulletin(
    session: requests.Session,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[tuple[int, int], str]]:
    competitions = _request_json(session, "competitions")["data"]
    try:
        labels = market_labels(_request_json(session, "get_market_config").get("data", {}))
    except (requests.RequestException, RuntimeError, ValueError):
        LOG.exception("IdDaa market-name configuration unavailable; reporting market codes")
        labels = {}
    payload = _request_json(
        session,
        "events",
        {"st": 1, "type": 0, "version": 0, "live": "true"},
    )
    events = payload.get("data", {}).get("events", [])
    return competitions, events, labels


def competition_league_ids(competitions: list[dict[str, Any]]) -> dict[int, int]:
    league_by_competition_ref = {
        competition_ref: league_id
        for league_id, competition_ref in IDDAA_COMPETITION_REFS.items()
    }
    league_by_competition_id = {
        competition_id: league_id
        for league_id, competition_id in IDDAA_COMPETITION_IDS.items()
    }
    result: dict[int, int] = {}
    for competition in competitions:
        if str(competition.get("si", "")) != "1":
            continue
        try:
            competition_ref = abs(int(competition.get("cref", 0)))
            own_competition_id = int(competition.get("i", 0))
        except (TypeError, ValueError):
            continue
        league_id = league_by_competition_ref.get(competition_ref)
        # Prefer the stable API-Football ref where available. Fall back to
        # verified IdDaa catalogue IDs for leagues whose cref is provider-local.
        if league_id is None:
            league_id = league_by_competition_id.get(own_competition_id)
        if league_id is None and own_competition_id in {1220, 1219, 1221}:
            league_id = 144
        if league_id is None and own_competition_id == 57705:
            league_id = 207  # Switzerland Super League; IdDaa publishes a provider-specific ref.
        # IdDaa's current Champions League catalogue no longer exposes the
        # API-Football league ID as cref. Match its exact football competition
        # name so the daily bulletin does not silently skip those fixtures.
        if league_id is None:
            competition_name = normalize(str(competition.get("n", "")))
            # IdDaa's current European competition catalogue uses provider
            # competition refs instead of API-Football league IDs. Match the
            # exact football competition names so these fixtures are included
            # in the odds import.
            european_competitions = {
                "uefa sampiyonlar ligi": 2,
                "uefa avrupa ligi": 3,
                "uefa avrupa konferans ligi": 848,
                "uefa konferans ligi": 848,
                "almanya bundesliga": 78,
                "arjantin primera lpf kapanis": 128,
                "arjantin primera lpf acilis": 128,
            }
            league_id = european_competitions.get(competition_name)
        if league_id is not None:
            result[int(competition["i"])] = league_id
    return result


def match_markets(
    event: dict[str, Any], labels: dict[tuple[int, int], str] | None = None
) -> dict[str, Any]:
    markets = []
    for market in event.get("m", []):
        selections = [
            {
                "id": outcome.get("no"),
                "name": outcome.get("n"),
                "odds": outcome.get("odd"),
                "display_odds": outcome.get("wodd"),
            }
            for outcome in market.get("o", [])
        ]
        if selections:
            markets.append(
                {
                    "market_id": market.get("st"),
                    "sport_type": market.get("t"),
                    "market_name": market.get("name") or market.get("n") or market.get("sn") or (labels or {}).get((int(market.get("t", -1)), int(market.get("st", -1)))),
                    "line": market.get("sov"),
                    "selections": selections,
                }
            )
    return {
        "source": "iddaa.com",
        "event_id": event.get("i"),
        "home_team": event.get("hn"),
        "away_team": event.get("an"),
        "markets": markets,
    }


def summarize_markets(
    events: list[dict[str, Any]], labels: dict[tuple[int, int], str] | None = None
) -> dict[str, Any]:
    """Summarize available market codes, labels, and event coverage."""
    counts: dict[tuple[str, str], int] = {}
    event_market_counts: list[int] = []
    for event in events:
        markets = [market for market in event.get("m", []) if market.get("o")]
        event_market_counts.append(len(markets))
        for market in markets:
            code = str(market.get("st", "unknown"))
            label = str(
                market.get("name")
                or market.get("n")
                or market.get("sn")
                or (labels or {}).get((int(market.get("t", -1)), int(market.get("st", -1))))
                or ""
            )
            key = (code, label)
            counts[key] = counts.get(key, 0) + 1
    return {
        "market_types": [
            {"market_id": code, "market_name": label or None, "events": count}
            for (code, label), count in sorted(counts.items(), key=lambda item: (item[0][0], item[0][1]))
        ],
        "event_market_count_min": min(event_market_counts, default=0),
        "event_market_count_max": max(event_market_counts, default=0),
        "event_market_count_average": round(sum(event_market_counts) / len(event_market_counts), 2)
        if event_market_counts
        else 0,
    }


def _date(value: str) -> date:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(ISTANBUL).date()


def build_odds_diagnostics(
    *,
    matches: list[dict[str, Any]],
    mapped_leagues: set[int],
    events_by_league: Counter[int],
    matched_event_by_fixture: dict[int, dict[str, Any]],
    unmatched_details: list[dict[str, Any]],
    match_day: date,
    checked_at: str,
) -> list[dict[str, Any]]:
    """Classify the latest bulletin check for every tracked fixture."""
    failed_candidate_ids = {
        int(candidate["match_id"])
        for detail in unmatched_details
        for candidate in detail.get("candidate_fixtures", [])
        if candidate.get("match_id") is not None
    }
    failed_candidate_ids.update(
        int(detail["candidate_match_id"])
        for detail in unmatched_details
        if detail.get("candidate_match_id") is not None
    )
    diagnostics: list[dict[str, Any]] = []
    for match in matches:
        match_id = int(match["id"])
        league_id = int(match["league_id"])
        matched_event = matched_event_by_fixture.get(match_id)
        if league_id not in mapped_leagues:
            reason_code = "competition_not_mapped"
        elif matched_event and matched_event["priced_market_count"]:
            reason_code = "odds_available"
        elif matched_event and matched_event.get("event_id") is not None:
            reason_code = "event_without_priced_markets"
        elif matched_event is not None:
            reason_code = "quote_without_priced_markets"
        elif not events_by_league[league_id]:
            reason_code = "no_events_for_league"
        elif match_id in failed_candidate_ids:
            reason_code = "event_fixture_match_failed"
        else:
            reason_code = "fixture_not_in_iddaa_bulletin"
        related_unmatched_events = [
            {
                "event_home": detail.get("home"),
                "event_away": detail.get("away"),
                "event_kickoff": detail.get("kickoff"),
                "reason": detail.get("reason"),
            }
            for detail in unmatched_details
            if detail.get("league_id") == league_id
            and match_id in failed_candidate_ids
        ][:5]
        diagnostics.append(
            {
                "match_id": match_id,
                "check_date": match_day.isoformat(),
                "status": "available" if reason_code == "odds_available" else "missing",
                "reason_code": reason_code,
                "reason_detail": {
                    "league_id": league_id,
                    "iddaa_events_for_league": events_by_league[league_id],
                    "iddaa_event_id": matched_event.get("event_id") if matched_event else None,
                    "iddaa_event": (
                        {"home": matched_event["home"], "away": matched_event["away"]}
                        if matched_event and matched_event.get("event_id") is not None
                        else None
                    ),
                    "priced_market_count": (
                        matched_event["priced_market_count"] if matched_event else 0
                    ),
                    "related_unmatched_events": related_unmatched_events,
                },
                "checked_at": checked_at,
            }
        )
    return diagnostics


def import_daily_odds(
    db: SupabaseRestClient,
    *,
    match_day: date,
    session: requests.Session | None = None,
    only_uncovered: bool = False,
) -> dict[str, Any]:
    http = session or requests.Session()
    http.headers.update({"Accept": "application/json", "User-Agent": "mac-analiz-app/1.0"})
    competitions, events, labels = fetch_bulletin(http)
    comp_map = competition_league_ids(competitions)
    tracked = {league.id for league in TRACKED_LEAGUES}
    target_competitions = {
        competition_id: league_id
        for competition_id, league_id in comp_map.items()
        if league_id in tracked
    }
    mapped_leagues = set(target_competitions.values())
    missing_leagues = REQUIRED_IDDAA_LEAGUES - mapped_leagues
    if missing_leagues:
        LOG.warning("IdDaa catalogue currently has no exact match for app league IDs: %s", sorted(missing_leagues))
    if not target_competitions:
        raise RuntimeError("IdDaa competitions response did not match any configured target leagues")

    start = datetime.combine(match_day, datetime_time.min, tzinfo=ISTANBUL).astimezone(timezone.utc)
    end = datetime.combine(
        match_day + timedelta(days=1), datetime_time.min, tzinfo=ISTANBUL
    ).astimezone(timezone.utc)
    match_filters = {
        "league_id": f"in.({','.join(str(league_id) for league_id in sorted(tracked))})",
        "match_date": f"gte.{start.isoformat()}",
        "and": f"(match_date.lt.{end.isoformat()})",
    }
    if not only_uncovered:
        match_filters["status"] = "in.(scheduled,live)"
    all_day_matches = db.select_all(
        "matches",
        columns="id,league_id,home_team_id,away_team_id,match_date,status",
        filters=match_filters,
        order="match_date.asc,id.asc",
    )
    matches = [
        row for row in all_day_matches if int(row["league_id"]) in mapped_leagues
    ]
    team_ids = sorted(
        {
            int(team_id)
            for match in matches
            for team_id in (match.get("home_team_id"), match.get("away_team_id"))
            if team_id is not None
        }
    )
    teams: list[dict[str, Any]] = []
    for offset in range(0, len(team_ids), 100):
        team_chunk = team_ids[offset : offset + 100]
        teams.extend(
            db.select_all(
                "teams",
                columns="id,name",
                filters={"id": f"in.({','.join(map(str, team_chunk))})"},
                order="id.asc",
            )
        )
    team_names = {int(row["id"]): str(row["name"]) for row in teams}
    covered_match_ids: set[int] = set()
    if only_uncovered and matches:
        match_ids = [int(row["id"]) for row in matches]
        for offset in range(0, len(match_ids), 100):
            chunk = match_ids[offset : offset + 100]
            latest = db.rpc("latest_iddaa_quotes", {"p_match_ids": chunk})
            covered_match_ids.update(
                int(row["match_id"]) for row in latest if _quote_has_priced_market(row)
            )
    index: dict[tuple[int, date], list[dict[str, Any]]] = {}
    for match in matches:
        if int(match["league_id"]) not in target_competitions.values():
            continue
        if not only_uncovered and match.get("status") not in ("scheduled", "live"):
            continue
        home = team_names.get(int(match["home_team_id"]))
        away = team_names.get(int(match["away_team_id"]))
        if not home or not away:
            continue
        day = _date(str(match["match_date"]))
        key = (int(match["league_id"]), day)
        match["_home_name"] = home
        match["_away_name"] = away
        index.setdefault(key, []).append(match)

    now = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []
    seen_events: set[int] = set()
    matched_ids: set[int] = set()
    unmatched = 0
    unmatched_details: list[dict[str, Any]] = []
    selected_events = 0
    selected_market_events: list[dict[str, Any]] = []
    selected_events_by_league: Counter[int] = Counter()
    matched_event_by_fixture: dict[int, dict[str, Any]] = {}
    for event in events:
        competition_id = int(event.get("ci", -1))
        league_id = target_competitions.get(competition_id)
        if league_id is None:
            continue
        kickoff = datetime.fromtimestamp(int(event["d"]), timezone.utc).astimezone(ISTANBUL)
        if kickoff.date() != match_day:
            continue
        selected_events += 1
        selected_events_by_league[league_id] += 1
        selected_market_events.append(event)
        home, away = str(event.get("hn", "")), str(event.get("an", ""))
        day_fixtures = index.get((league_id, kickoff.date()), [])
        candidates = [
            row for row in day_fixtures
            if int(row["id"]) not in matched_ids
            and event_matches_fixture_order(
                home, away, str(row["_home_name"]), str(row["_away_name"])
            )
        ]
        candidates = _collapse_exact_duplicate_fixtures(candidates)
        ambiguous_exact_candidates = False
        if len(candidates) > 1:
            ranked = sorted(
                candidates,
                key=lambda row: abs(
                    datetime.fromisoformat(str(row["match_date"]).replace("Z", "+00:00"))
                    - kickoff.astimezone(timezone.utc)
                ).total_seconds(),
            )
            closest_seconds = abs(
                datetime.fromisoformat(str(ranked[0]["match_date"]).replace("Z", "+00:00"))
                - kickoff.astimezone(timezone.utc)
            ).total_seconds()
            next_seconds = abs(
                datetime.fromisoformat(str(ranked[1]["match_date"]).replace("Z", "+00:00"))
                - kickoff.astimezone(timezone.utc)
            ).total_seconds()
            # Do not guess between duplicate provider fixtures whose kickoff
            # times are effectively tied; the ambiguity is reported below.
            if next_seconds - closest_seconds < 5 * 60:
                ambiguous_exact_candidates = True
                candidates = []
            else:
                candidates = [ranked[0]]
        if not candidates and not ambiguous_exact_candidates:
            contextual_candidates: list[tuple[dict[str, Any], float]] = []
            for row in day_fixtures:
                if int(row["id"]) in matched_ids:
                    continue
                fixture_home, fixture_away = str(row["_home_name"]), str(row["_away_name"])
                home_matches = team_names_match(home, fixture_home)
                away_matches = team_names_match(away, fixture_away)
                # Require one side to match normally and the other to be a
                # plausible provider variant; never infer a home/away swap.
                if home_matches == away_matches:
                    continue
                if team_names_match(home, fixture_away) or team_names_match(away, fixture_home):
                    continue
                variant_name, fixture_name = (
                    (away, fixture_away) if home_matches else (home, fixture_home)
                )
                if not contextual_team_name_match(variant_name, fixture_name):
                    continue
                fixture_kickoff = datetime.fromisoformat(
                    str(row["match_date"]).replace("Z", "+00:00")
                )
                kickoff_delta = abs(fixture_kickoff - kickoff.astimezone(timezone.utc))
                if kickoff_delta <= CONTEXTUAL_KICKOFF_TOLERANCE:
                    contextual_candidates.append((row, kickoff_delta.total_seconds()))
            if len(contextual_candidates) == 1:
                row, kickoff_delta = contextual_candidates[0]
                candidates = [row]
                LOG.warning(
                    "Contextual auto-match: event %r - %r matched fixture %s %r - %r "
                    "using the other team and kickoff within 30 minutes (delta=%ss)",
                    home, away, row["id"], row["_home_name"], row["_away_name"],
                    int(kickoff_delta),
                )
        if not candidates:
            unmatched += 1
            same_day_league = index.get((league_id, kickoff.date()), [])
            team_mismatch_candidates = []
            for row in same_day_league:
                db_home = team_names.get(int(row["home_team_id"]), "")
                db_away = team_names.get(int(row["away_team_id"]), "")
                if team_names_match(db_home, home) or team_names_match(db_home, away) or team_names_match(db_away, home) or team_names_match(db_away, away):
                    team_mismatch_candidates.append(
                        {"match_id": row["id"], "home": db_home, "away": db_away}
                    )
            detail = {
                "competition_id": competition_id,
                "league_id": league_id,
                "home": home,
                "away": away,
                "kickoff": kickoff.isoformat(),
                "reason": (
                    "ambiguous_exact_fixture_candidates"
                    if ambiguous_exact_candidates
                    else "no_unique_team_pair_match"
                ),
                "candidate_fixtures": team_mismatch_candidates[:5],
            }
            unmatched_details.append(detail)
            LOG.warning(
                "Unmatched IdDaa event: competition_id=%s league_id=%s home=%r away=%r kickoff=%s reason=%s same_day_league_fixtures=%s partial_team_candidates=%s",
                competition_id,
                league_id,
                event.get("hn"),
                event.get("an"),
                kickoff.isoformat(),
                (
                    "multiple_exact_candidates_have_indistinguishable_kickoffs"
                    if ambiguous_exact_candidates
                    else "team_names_or_home_away_order_do_not_match_or_fixture_already_matched"
                ),
                len(same_day_league),
                team_mismatch_candidates[:5],
            )
            continue
        target = min(
            candidates,
            key=lambda row: abs(
                (datetime.fromisoformat(str(row["match_date"]).replace("Z", "+00:00")) - kickoff.astimezone(timezone.utc)).total_seconds()
            ),
        )
        match_kickoff = datetime.fromisoformat(str(target["match_date"]).replace("Z", "+00:00"))
        if abs((match_kickoff - kickoff.astimezone(timezone.utc)).total_seconds()) > 6 * 3600:
            unmatched += 1
            detail = {
                "competition_id": competition_id,
                "league_id": league_id,
                "home": home,
                "away": away,
                "kickoff": kickoff.isoformat(),
                "reason": "kickoff_diff_over_6h",
                "candidate_match_id": target["id"],
                "candidate_home": team_names.get(int(target["home_team_id"])),
                "candidate_away": team_names.get(int(target["away_team_id"])),
                "candidate_kickoff": match_kickoff.isoformat(),
            }
            unmatched_details.append(detail)
            LOG.warning(
                "Unmatched IdDaa event: competition_id=%s league_id=%s home=%r away=%r kickoff=%s reason=kickoff_diff_over_6h candidate_match_id=%s candidate_home=%r candidate_away=%r candidate_kickoff=%s",
                competition_id,
                league_id,
                event.get("hn"),
                event.get("an"),
                kickoff.isoformat(),
                target["id"],
                team_names.get(int(target["home_team_id"])),
                team_names.get(int(target["away_team_id"])),
                match_kickoff.isoformat(),
            )
            continue
        event_id = int(event["i"])
        if event_id in seen_events:
            continue
        seen_events.add(event_id)
        matched_ids.add(int(target["id"]))
        quote_payload = match_markets(event, labels)
        priced_market_count = sum(
            1
            for market in quote_payload["markets"]
            if any(
                _is_valid_price(
                    selection.get("odds") or selection.get("display_odds")
                )
                for selection in market.get("selections", [])
            )
        )
        matched_event_by_fixture[int(target["id"])] = {
            "event_id": event_id,
            "home": home,
            "away": away,
            "priced_market_count": priced_market_count,
        }
        if int(target["id"]) in covered_match_ids:
            continue
        records.append(
            {
                "match_id": int(target["id"]),
                "bookmaker": "iddaa.com",
                "odds": quote_payload,
                "source_updated_at": now,
                "captured_at": now,
            }
        )

    if selected_events and not matched_ids and not unmatched:
        raise RuntimeError(
            f"IdDaa returned {selected_events} target-league events for {match_day}, "
            "but produced no unique fixture matches"
        )
    if records:
        db.insert("odds_quote_history", records)
    match_ids_for_diagnostics = [int(row["id"]) for row in all_day_matches]
    stored_quotes: list[dict[str, Any]] = []
    for offset in range(0, len(match_ids_for_diagnostics), 100):
        chunk = match_ids_for_diagnostics[offset : offset + 100]
        if chunk:
            stored_quotes.extend(
                db.rpc("latest_iddaa_quotes", {"p_match_ids": chunk})
            )
    for quote in stored_quotes:
        try:
            match_id = int(quote["match_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if match_id in matched_event_by_fixture:
            continue
        if _quote_has_priced_market(quote):
            payload = quote.get("odds")
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except ValueError:
                    payload = {}
            market_count = sum(
                1
                for market in (payload or {}).get("markets", [])
                if isinstance(market, dict)
                and any(
                    _is_valid_price(
                        selection.get("odds") or selection.get("display_odds")
                    )
                    for selection in market.get("selections", [])
                    if isinstance(selection, dict)
                )
            )
            matched_event_by_fixture[match_id] = {
                "event_id": None,
                "home": None,
                "away": None,
                "priced_market_count": market_count,
            }
        elif quote:
            matched_event_by_fixture[match_id] = {
                "event_id": None,
                "home": None,
                "away": None,
                "priced_market_count": 0,
            }
    checked_at = datetime.now(timezone.utc).isoformat()
    diagnostics = build_odds_diagnostics(
        matches=all_day_matches,
        mapped_leagues=mapped_leagues,
        events_by_league=selected_events_by_league,
        matched_event_by_fixture=matched_event_by_fixture,
        unmatched_details=unmatched_details,
        match_day=match_day,
        checked_at=checked_at,
    )
    for offset in range(0, len(diagnostics), 100):
        db.upsert(
            "match_odds_diagnostics",
            diagnostics[offset : offset + 100],
            on_conflict="match_id,check_date",
            return_representation=False,
            retry_on_timeout=True,
        )
    return {
        "competitions_matched": len(target_competitions),
        "leagues_missing_from_iddaa_catalogue": sorted(missing_leagues),
        "events_for_day": selected_events,
        "events_matched": len(matched_ids),
        "quotes_saved": len(records),
        "events_unmatched": unmatched,
        "unmatched_details": unmatched_details,
        "markets": summarize_markets(selected_market_events, labels),
        "diagnostics_saved": len(diagnostics),
        "diagnostic_reasons": dict(Counter(row["reason_code"] for row in diagnostics)),
    }


def _is_valid_price(value: object) -> bool:
    try:
        price = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(price) and price > 1


def _quote_has_priced_market(quote: dict[str, Any]) -> bool:
    payload = quote.get("odds")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return False
    if not isinstance(payload, dict):
        return False
    return any(
        _is_valid_price(selection.get("odds") or selection.get("display_odds"))
        for market in payload.get("markets", [])
        if isinstance(market, dict)
        for selection in market.get("selections", [])
        if isinstance(selection, dict)
    )


def record_failed_odds_import(
    db: SupabaseRestClient, *, match_day: date, error_type: str
) -> int:
    """Record failed checks for fixtures that still have no priced quote."""
    day_start = datetime.combine(match_day, datetime_time.min, tzinfo=ISTANBUL)
    start = day_start.astimezone(timezone.utc)
    end = (day_start + timedelta(days=1)).astimezone(timezone.utc)
    tracked_ids = sorted(league.id for league in TRACKED_LEAGUES)
    matches = db.select_all(
        "matches",
        columns="id",
        filters={
            "league_id": f"in.({','.join(map(str, tracked_ids))})",
            "match_date": f"gte.{start.isoformat()}",
            "and": f"(match_date.lt.{end.isoformat()},status.in.(scheduled,live))",
        },
        order="match_date.asc,id.asc",
    )
    match_ids = [int(row["id"]) for row in matches]
    quotes: list[dict[str, Any]] = []
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        if chunk:
            quotes.extend(db.rpc("latest_iddaa_quotes", {"p_match_ids": chunk}))
    covered_ids = {
        int(quote["match_id"])
        for quote in quotes
        if quote.get("match_id") is not None and _quote_has_priced_market(quote)
    }
    missing = [match_id for match_id in match_ids if match_id not in covered_ids]
    checked_at = datetime.now(timezone.utc).isoformat()
    diagnostics = [
        {
            "match_id": match_id,
            "check_date": match_day.isoformat(),
            "status": "missing",
            "reason_code": "odds_import_failed",
            "reason_detail": {
                "error_type": error_type[:80],
                "reason": "IdDaa bülteni alınamadı; bu kontrol çalışmasında neden doğrulanamadı.",
            },
            "checked_at": checked_at,
        }
        for match_id in missing
    ]
    for offset in range(0, len(diagnostics), 100):
        db.upsert(
            "match_odds_diagnostics",
            diagnostics[offset : offset + 100],
            on_conflict="match_id,check_date",
            return_representation=False,
            retry_on_timeout=True,
        )
    return len(diagnostics)


def write_github_summary(match_day: date, summary: dict[str, Any]) -> None:
    """Add odds coverage and catalogue gaps to the Actions run summary."""
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    league_labels = {
        league.id: f"{league.name} ({league.country})"
        for league in TRACKED_LEAGUES
    }
    missing_leagues = ", ".join(
        f"{league_id}: {league_labels.get(league_id, 'Bilinmeyen lig')}"
        for league_id in summary["leagues_missing_from_iddaa_catalogue"]
    ) or "Yok"
    diagnostic_labels = {
        "odds_available": "Oran bulundu",
        "competition_not_mapped": "Lig IdDaa kataloğunda eşleşmedi",
        "no_events_for_league": "Bültende lig maçı yok",
        "fixture_not_in_iddaa_bulletin": "Maç bültende listelenmemiş",
        "event_fixture_match_failed": "Bülten maçı fikstürle eşleşmedi",
        "event_without_priced_markets": "Eşleşen maçta fiyatlı market yok",
        "quote_without_priced_markets": "Kayıtlı oran anlığında fiyatlı market yok",
        "odds_import_failed": "Oran alma adımı başarısız",
    }
    lines = [
        "## IdDaa oran kapsamı",
        f"- Tarih: {match_day.isoformat()}",
        f"- Eşleşen: {summary['events_matched']} / {summary['events_for_day']}",
        f"- Kaydedilen oran anlıkları: {summary['quotes_saved']}",
        f"- Eşleşmeyen: {summary['events_unmatched']}",
        f"- Katalogda eşleşmeyen lig ID'leri: {missing_leagues}",
        f"- Maç başına neden kaydı: {summary.get('diagnostics_saved', 0)}",
    ]
    if summary.get("diagnostic_reasons"):
        lines.extend(
            "- Tanı: "
            f"{diagnostic_labels.get(reason, reason)} — {count} maç"
            for reason, count in sorted(summary["diagnostic_reasons"].items())
        )
    if summary["unmatched_details"]:
        lines.extend([
            "",
            "| Lig ID | IdDaa maçı | Başlama | Olası fikstür | Neden |",
            "|---:|---|---|---|---|",
        ])
        for item in summary["unmatched_details"]:
            matchup = f"{item['home']} — {item['away']}".replace("|", "\\|")
            candidates = item.get("candidate_fixtures", [])
            if candidates:
                candidate_text = "; ".join(
                    f"{candidate['home']} — {candidate['away']} (ID {candidate['match_id']})"
                    for candidate in candidates
                )
            elif item.get("candidate_match_id"):
                candidate_text = (
                    f"{item.get('candidate_home')} — {item.get('candidate_away')} "
                    f"(ID {item['candidate_match_id']})"
                )
            else:
                candidate_text = "—"
            candidate_text = candidate_text.replace("|", "\\|")
            lines.append(
                f"| {item['league_id']} | {matchup} | {item['kickoff']} | "
                f"{candidate_text} | {item['reason']} |"
            )
    try:
        with open(summary_path, "a", encoding="utf-8") as summary_file:
            summary_file.write("\n".join(lines) + "\n")
    except OSError:
        LOG.exception("Could not write IdDaa coverage to the GitHub Actions summary")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    day = parser.add_mutually_exclusive_group()
    day.add_argument("--date", help="Istanbul calendar date (YYYY-MM-DD); defaults to today")
    day.add_argument("--tomorrow", action="store_true", help="Use tomorrow in Istanbul")
    parser.add_argument("--retries", type=int, default=3, help="Attempts before reporting failure")
    parser.add_argument(
        "--allow-partial-retry",
        action="store_true",
        help="Retry a partial import after matching logic is fixed; existing quotes are retained",
    )
    args = parser.parse_args()
    if args.retries < 1 or args.retries > 5:
        parser.error("--retries must be between 1 and 5")
    match_day = date.fromisoformat(args.date) if args.date else datetime.now(ISTANBUL).date()
    if args.tomorrow:
        match_day += timedelta(days=1)
    settings = get_settings()
    db = SupabaseRestClient(settings.supabase_url, settings.supabase_service_role_key)

    for attempt in range(1, args.retries + 1):
        try:
            summary = import_daily_odds(
                db,
                match_day=match_day,
                only_uncovered=args.allow_partial_retry,
            )
            print({"date": match_day.isoformat(), "iddaa_odds": summary})
            write_github_summary(match_day, summary)
            unmatched = summary["events_unmatched"]
            if unmatched:
                total = summary["events_for_day"]
                LOG.warning(
                    "IdDaa odds import completed with partial coverage: "
                    "%s of %s target events could not be matched; saved %s quotes",
                    unmatched,
                    total,
                    summary["quotes_saved"],
                )
                # A few unmatched names must not block results and analysis.
                # Fail only when most of the bulletin cannot be matched.
                if unmatched > total * MAX_UNMATCHED_SHARE:
                    raise SystemExit(2)
                print(f"::warning::IdDaa: {unmatched}/{total} maç eşleşmedi")
            return
        except Exception:
            LOG.exception("IdDaa odds import failed (attempt %s/%s)", attempt, args.retries)
            if attempt == args.retries:
                try:
                    stored = record_failed_odds_import(
                        db, match_day=match_day, error_type="provider_or_transport_error"
                    )
                    LOG.error(
                        "Stored failed odds-check diagnostics for %s uncovered fixtures",
                        stored,
                    )
                except Exception:
                    LOG.exception("Could not persist failed odds-import diagnostics")
                raise
            time.sleep(30 * attempt)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
