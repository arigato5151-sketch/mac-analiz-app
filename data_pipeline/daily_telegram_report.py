"""Write today's odds and AI commentary coverage to the workflow summary."""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from config.settings import get_supabase_admin_settings
from data_pipeline.fetch_iddaa_odds import (
    IDDAA_COMPETITION_IDS,
    IDDAA_COMPETITION_REFS,
)
from db.db_client import DatabaseError, SupabaseRestClient

ISTANBUL = ZoneInfo("Europe/Istanbul")
LEAGUE_IDS_WITH_IDDAA_MAPPING = set(IDDAA_COMPETITION_IDS) | set(
    IDDAA_COMPETITION_REFS
)
ODDS_REASON_LABELS = {
    "odds_available": "Kontrol sırasında oran bulunmuş, mevcut kayıtta artık yok",
    "competition_not_mapped": "Lig IdDaa katalog eşlemesinde tanımlı değil",
    "no_events_for_league": "Bugünkü IdDaa bülteninde bu lig için maç yok",
    "fixture_not_in_iddaa_bulletin": "Maç IdDaa bülteninde listelenmemiş",
    "event_fixture_match_failed": "Bülten maçı var, uygulama fikstürüyle eşleştirilememiş",
    "event_without_priced_markets": "Bülten maçı eşleşmiş, fiyatlı market sunulmamış",
    "quote_without_priced_markets": "Kayıtlı oran anlığında fiyatlı market bulunmamış",
    "odds_import_failed": "Oran alma işlemi hata vermiş",
}


def _normalize(value: object) -> str:
    value = str(value or "").casefold().translate(
        str.maketrans({"ı": "i", "İ": "i"})
    )
    decomposed = unicodedata.normalize("NFKD", value)
    decomposed = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return " ".join(re.sub(r"[^a-z0-9]+", " ", decomposed).split())


def _odds_payload(quote: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(quote, dict):
        return None
    payload = quote.get("odds")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return None
    if not isinstance(payload, dict) or payload.get("source") != "iddaa.com":
        return None
    return payload


def _priced_selections(market: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for selection in market.get("selections", []):
        if not isinstance(selection, dict):
            continue
        try:
            price = float(selection.get("odds") or selection.get("display_odds"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(price) and price > 1:
            result.append(selection)
    return result


def market_category(market: dict[str, Any]) -> str:
    """Map a source market label to a stable, user-readable category."""
    name = _normalize(market.get("market_name"))
    market_id = str(market.get("market_id") or "")
    selections = {
        _normalize(item.get("name") or item.get("id"))
        for item in market.get("selections", [])
        if isinstance(item, dict)
    }
    first_half = any(
        token in name for token in ("1 yari", "ilk yari", "ilk devre")
    )
    second_half = any(
        token in name for token in ("2 yari", "ikinci yari", "2 devre", "ikinci devre")
    )
    generic_half = "yari" in name and not first_half and not second_half
    period = (
        "İlk yarı"
        if first_half
        else "İkinci yarı"
        if second_half
        else "Yarı"
        if generic_half
        else ""
    )
    is_total = (
        {"alt", "ust"}.issubset(selections)
        or {"under", "over"}.issubset(selections)
        or any(token in name for token in ("alt ust", "under over", "toplam gol"))
    )
    is_result = (
        selections in ({"1", "x", "2"}, {"1", "0", "2"})
        or "mac sonucu" in name
    )

    if market_id == "720" or "karsilikli gol" in name or selections.intersection(
        {"var", "yok", "evet", "hayir", "yes", "no"}
    ):
        if market_id == "720":
            return "Yarı bazlı gol marketi"
        return f"{period} karşılıklı gol" if period else "Karşılıklı gol"
    if market_id == "6" or "yari bazli gol" in name:
        return "Yarı bazlı gol marketi"
    if market_id in {"603", "604", "203", "207"} or "takim gol" in name:
        return f"{period} takım golü" if period else "Takım golü"
    if is_total:
        return f"{period} alt/üst" if period else "Toplam gol alt/üst"
    if is_result:
        return f"{period} sonucu" if period else "Maç sonucu (1X2)"
    if any(token in name for token in ("korner", "corner")):
        return "Korner"
    if any(token in name for token in ("kart", "card")):
        return "Kart"
    return f"{period} diğer marketler" if period else "Diğer marketler"


def build_daily_report(
    *,
    match_day: date,
    matches: list[dict[str, Any]],
    quotes: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]] | None,
    analyses: list[dict[str, Any]] | None,
    teams: dict[int, str],
    analysis_available: bool = True,
    diagnostics_available: bool = True,
) -> str:
    """Format per-day odds coverage, causes, market mix, and AI coverage."""
    quotes_by_match = {
        int(row["match_id"]): row for row in quotes if row.get("match_id") is not None
    }
    analysis_by_match = {
        int(row["match_id"]): row
        for row in (analyses or [])
        if row.get("match_id") is not None
    }
    diagnostics_by_match = {
        int(row["match_id"]): row
        for row in (diagnostics or [])
        if row.get("match_id") is not None
    }
    market_matches: dict[str, set[int]] = defaultdict(set)
    odds_match_ids: set[int] = set()
    reason_matches: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
    ai_count = 0
    missing_ai: list[str] = []

    for match in matches:
        match_id = int(match["id"])
        league_id = int(match.get("league_id") or 0)
        home = teams.get(int(match.get("home_team_id") or 0), "Ev sahibi")
        away = teams.get(int(match.get("away_team_id") or 0), "Deplasman")
        label = f"{home} – {away}"
        quote = quotes_by_match.get(match_id)
        payload = _odds_payload(quote)
        categories: set[str] = set()
        if payload:
            for market in payload.get("markets", []):
                if not isinstance(market, dict) or not _priced_selections(market):
                    continue
                categories.add(market_category(market))
        if categories:
            odds_match_ids.add(match_id)
            for category in categories:
                market_matches[category].add(match_id)
        else:
            diagnostic = diagnostics_by_match.get(match_id)
            reason_code = str((diagnostic or {}).get("reason_code") or "")
            if reason_code:
                reason = ODDS_REASON_LABELS.get(
                    reason_code, "Oran kontrolü için bilinmeyen neden kodu"
                )
            elif quote is not None:
                reason = "IdDaa kaydı var, ancak fiyatlı market/seçim yok"
            elif not diagnostics_available:
                reason = "Oran tanı tablosu okunamadı"
            elif league_id not in LEAGUE_IDS_WITH_IDDAA_MAPPING:
                reason = "Lig IdDaa eşlemesinde tanımlı değil"
            elif diagnostic is None:
                reason = "Bu maç için IdDaa kontrol kaydı yok"
            else:
                reason = "Bu maç için IdDaa kontrol kaydı yok"
            details = (diagnostic or {}).get("reason_detail") or {}
            related = details.get("related_unmatched_events", [])
            event_label = None
            if related and isinstance(related[0], dict):
                event_label = (
                    f"IdDaa: {related[0].get('event_home', '?')} – "
                    f"{related[0].get('event_away', '?')}"
                )
            reason_matches[reason].append((label, event_label))

        analysis = analysis_by_match.get(match_id, {})
        analysis_json = analysis.get("analysis_json") or {}
        if isinstance(analysis_json, dict) and analysis_json.get("ai_analysis"):
            ai_count += 1
        else:
            missing_ai.append(label)

    lines = [
        f"## Günlük Telegram raporu — {match_day:%d.%m.%Y}",
        f"- Günün maçları: {len(matches)}",
        f"- Oranı olan maç: {len(odds_match_ids)} / {len(matches)}",
        f"- Oranı olmayan maç: {len(matches) - len(odds_match_ids)}",
    ]
    if reason_matches:
        lines.append("- Oran bulunmama nedenleri:")
        for reason, fixtures in sorted(reason_matches.items()):
            examples = ", ".join(
                f"{fixture} ({event})" if event else fixture
                for fixture, event in fixtures[:4]
            )
            extra = f" (+{len(fixtures) - 4} maç)" if len(fixtures) > 4 else ""
            lines.append(f"  - {reason}: {len(fixtures)} — {examples}{extra}")
    if market_matches:
        lines.append("- Oran market çeşitliliği (market başına en az bir fiyatı olan maç):")
        lines.extend(
            f"  - {category}: {len(match_ids)} maç"
            for category, match_ids in sorted(
                market_matches.items(), key=lambda item: (-len(item[1]), item[0])
            )
        )
        if any(category.startswith("Yarı ") for category in market_matches):
            lines.append(
                "  - Not: Bülten bazı market adlarında yalnızca 'Yarı' dediği için "
                "1. ve 2. yarı ayrımı ayrı doğrulanamıyor."
            )
    else:
        lines.append("- Oran market çeşitliliği: Fiyat içeren market kaydı yok")

    if analysis_available:
        lines.extend(
            [
                f"- AI yorumu üretilen maç: {ai_count} / {len(matches)}",
                f"- AI yorumu üretilmeyen maç: {len(matches) - ai_count}",
            ]
        )
        if missing_ai:
            examples = ", ".join(missing_ai[:5])
            extra = f" (+{len(missing_ai) - 5} maç)" if len(missing_ai) > 5 else ""
            lines.append(f"  - Yorum kaydı olmayanlar: {examples}{extra}")
    else:
        lines.append("- AI yorum durumu: Önbellek tablosu okunamadı")
    if not diagnostics_available:
        lines.append(
            "- Oran nedenleri güvenilir biçimde alınamadı; `053_match_odds_diagnostics` "
            "geçişinin uygulanıp uygulanmadığını kontrol edin."
        )
    return "\n".join(lines)


def collect_daily_report(
    db: SupabaseRestClient, *, now: datetime | None = None
) -> str:
    """Read today's fixture, quote, and cached AI commentary coverage."""
    reference = now or datetime.now(ISTANBUL)
    if reference.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    match_day = reference.astimezone(ISTANBUL).date()
    day_start = datetime.combine(match_day, time.min, tzinfo=ISTANBUL)
    start = day_start.astimezone(timezone.utc)
    end = (day_start + timedelta(days=1)).astimezone(timezone.utc)
    matches = db.select_all(
        "matches",
        columns="id,league_id,home_team_id,away_team_id,match_date,status",
        filters={
            "match_date": f"gte.{start.isoformat()}",
            "and": f"(match_date.lt.{end.isoformat()})",
        },
        order="match_date.asc,id.asc",
    )
    match_ids = [int(row["id"]) for row in matches]
    teams: dict[int, str] = {}
    team_ids = sorted(
        {
            int(team_id)
            for row in matches
            for team_id in (row.get("home_team_id"), row.get("away_team_id"))
            if team_id is not None
        }
    )
    for offset in range(0, len(team_ids), 100):
        chunk = team_ids[offset : offset + 100]
        if chunk:
            teams.update(
                {
                    int(row["id"]): str(row["name"])
                    for row in db.select_all(
                        "teams",
                        columns="id,name",
                        filters={"id": f"in.({','.join(map(str, chunk))})"},
                        order="id.asc",
                    )
                }
            )
    quotes: list[dict[str, Any]] = []
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        if chunk:
            quotes.extend(db.rpc("latest_iddaa_quotes", {"p_match_ids": chunk}))
    diagnostics: list[dict[str, Any]] = []
    diagnostics_available = True
    try:
        diagnostics = db.select_all(
            "match_odds_diagnostics",
            columns="match_id,reason_code,reason_detail,checked_at",
            filters={
                "check_date": f"eq.{match_day.isoformat()}",
                "match_id": f"in.({','.join(map(str, match_ids))})",
            }
            if match_ids
            else {"check_date": f"eq.{match_day.isoformat()}"},
            order="match_id.asc",
        )
    except DatabaseError:
        diagnostics_available = False
    analyses: list[dict[str, Any]] = []
    analysis_available = True
    for offset in range(0, len(match_ids), 100):
        chunk = match_ids[offset : offset + 100]
        if not chunk:
            continue
        try:
            analyses.extend(
                db.select_all(
                    "match_analysis_cache",
                    columns="match_id,analysis_json",
                    filters={"match_id": f"in.({','.join(map(str, chunk))})"},
                    order="match_id.asc",
                )
            )
        except DatabaseError:
            analysis_available = False
            analyses = []
            break
    return build_daily_report(
        match_day=match_day,
        matches=matches,
        quotes=quotes,
        diagnostics=diagnostics,
        analyses=analyses,
        teams=teams,
        analysis_available=analysis_available,
        diagnostics_available=diagnostics_available,
    )


def main() -> None:
    settings = get_supabase_admin_settings()
    db = SupabaseRestClient(settings.supabase_url, settings.supabase_service_role_key)
    report = collect_daily_report(db)
    print(report)
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as summary_file:
            summary_file.write("\n" + report + "\n")


if __name__ == "__main__":
    main()
