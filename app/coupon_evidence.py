"""Ground NVIDIA's explanation choices in the same rules used to settle coupons."""

from datetime import datetime, timezone
import math
from typing import Any

from app.coupon_results import settle_coupon_selection


def _number(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _form_phrases(rule: dict[str, Any]) -> tuple[str, str] | None:
    """Describe the same event from the current home and away teams' perspectives."""
    kind, outcome = rule["kind"], rule.get("outcome")
    if kind == "team_goals" or kind == "total_goals":
        limit = int(rule["line"])
        goals = f"en fazla {limit} gol" if outcome == "alt" else f"en az {limit + 1} gol"
        if kind == "total_goals":
            return (f"toplam {goals} oldu",) * 2
        scored = f"{goals} attı" if limit or outcome == "üst" else "gol atamadı"
        allowed = f"{goals} yedi" if limit or outcome == "üst" else "gol yemedi"
        return (scored, allowed) if rule["side"] == "home" else (allowed, scored)
    if kind == "btts":
        return ("iki takım da gol attı" if outcome == "yes" else "en az bir takım gol atamadı",) * 2
    return {
        ("double_chance", "1X"): ("yenilmedi", "kazanamadı"),
        ("double_chance", "X2"): ("kazanamadı", "yenilmedi"),
        ("double_chance", "12"): ("berabere kalmadı", "berabere kalmadı"),
        ("result", "home"): ("kazandı", "kaybetti"),
        ("result", "away"): ("kaybetti", "kazandı"),
        ("result", "draw"): ("berabere kaldı", "berabere kaldı"),
    }.get((kind, outcome))


def _recent_scores(history: list, team_id: int, kickoff: datetime) -> list[tuple[int, int]]:
    """Return goals scored and conceded, regardless of past venue."""
    scores = {}
    for row in history:
        if not isinstance(row, dict) or row.get("status") != "finished":
            continue
        try:
            played = datetime.fromisoformat(str(row["match_date"]).replace("Z", "+00:00"))
            if played.tzinfo is None or played >= kickoff or played >= datetime.now(timezone.utc):
                continue
            pair = int(row["home_team_id"]), int(row["away_team_id"])
            score = int(row["home_score"]), int(row["away_score"])
            if team_id in pair and min(score) >= 0:
                scores[played] = score if team_id == pair[0] else score[::-1]
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
    return [scores[t] for t in sorted(scores, reverse=True)[:5]]


def coupon_evidence(
    fixture: dict[str, Any], analysis: dict[str, Any], candidate: dict[str, Any],
) -> dict[str, str]:
    """Offer only evidence tied to this candidate. NVIDIA must select the basis."""
    rule = candidate["settlement"]
    forecast = analysis["forecast"]
    home, away = fixture["home_name"], fixture["away_name"]
    names = home, away
    support, risk = [], []
    for h, line in enumerate(forecast["score_matrix"]):
        for a, probability in enumerate(line):
            if not isinstance(probability, (float, int)) or not 0 < probability <= 1:
                continue
            status = settle_coupon_selection(
                candidate, {"status": "finished", "home_score": h, "away_score": a}
            )
            if status in ("won", "lost"):
                (support if status == "won" else risk).append((probability, h, a))
    if not support or not risk or not math.isclose(
        sum(p for p, _, _ in support + risk), 1.0, abs_tol=1e-5
    ):
        return {}
    win, lose = max(support), max(risk)
    contrary = f"Seçimi bozan en olası skor {lose[1]}-{lose[2]} (%{_number(100 * lose[0])})."
    kind = rule["kind"]
    model = ""
    if kind in ("team_goals", "total_goals"):
        side = rule.get("side")
        expected = [forecast.get("expected_home"), forecast.get("expected_away")]
        if side:
            idx = 0 if side == "home" else 1
            expected = [expected[idx]]
        if all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0 for x in expected):
            subject = names[idx] if side else "Maç"
            model = f"{subject} için gol beklentisi {_number(sum(expected), 2)}. "
        limit = int(rule["line"])
        low = "0" if not limit else f"0–{limit}"
        low_mass = sum(p for p, _, _ in (support if rule["outcome"] == "alt" else risk))
        model += (
            f"Modelde {low} gol olasılığı %{_number(100 * low_mass)}, "
            f"{limit + 1} veya daha fazla gol olasılığı %{_number(100 * (1 - low_mass))}. "
        )
    elif kind == "btts":
        matrix = forecast["score_matrix"]
        home_blank = sum(matrix[0])
        away_blank = sum(line[0] for line in matrix if line)
        model = (
            f"Modelde gol atma olasılığı {home} için %{_number(100 * (1 - home_blank))}, "
            f"{away} için %{_number(100 * (1 - away_blank))}. "
        )
    elif kind == "result":
        means = [sum(row[i] * row[0] for row in support + risk) for i in (1, 2)]
        model = f"Modelin gol beklentisi {home} için {_number(means[0], 2)}, {away} için {_number(means[1], 2)}. "
    elif kind == "double_chance":
        labels = (f"{home} galibiyeti", "beraberlik", f"{away} galibiyeti")
        parts = []
        for code, label in zip("1X2", labels):
            if code in rule["outcome"]:
                mass = sum(p for p, h, a in support if ("1" if h > a else "X" if h == a else "2") == code)
                parts.append(f"{label} %{_number(100 * mass)}")
        model = "Modelde " + ", ".join(parts) + ". "
    if kind not in ("team_goals", "total_goals"):
        model += f"Seçimi destekleyen en olası skor {win[1]}-{win[2]} (%{_number(100 * win[0])})."
    options = {"M": f"{candidate['market']} — {model.rstrip()} {contrary}"}
    phrases = _form_phrases(rule)
    if phrases and analysis.get("history"):
        details = []
        for idx, side in enumerate(("home", "away")):
            scores = _recent_scores(analysis["history"], int(fixture[f"{side}_team_id"]), fixture["kickoff"])
            if len(scores) < 3:
                continue
            hits = 0
            for scored, conceded in scores:
                h, a = (scored, conceded) if idx == 0 else (conceded, scored)
                hits += settle_coupon_selection(
                    candidate, {"status": "finished", "home_score": h, "away_score": a}
                ) == "won"
            if kind in ("btts", "total_goals"):
                text = f"{names[idx]} için son {len(scores)} maçın {hits} tanesinde {phrases[idx]}."
            else:
                text = f"{names[idx]} son {len(scores)} maçta {hits} kez {phrases[idx]}."
            details.append((hits, len(scores), text))
        if details and sum(h for h, _, _ in details) * 2 > sum(n for _, n, _ in details):
            details.sort(key=lambda item: item[0] / item[1], reverse=True)
            form = " ".join(
                ("Ancak " if hits * 2 < size else "") + text
                for hits, size, text in details
            )
            options["F"] = f"{candidate['market']} — {form} {contrary}"
    return {key: value for key, value in options.items() if len(value) <= 300}
