"""Ground NVIDIA's own explanations in the rules used to settle coupons."""

from difflib import SequenceMatcher
from datetime import datetime, timezone
import math
import re
from typing import Any

from app.commentary_language import turkish_commentary
from app.coupon_results import settle_coupon_selection


_BOTH_SCORE = "iki takımın da gol atma olasılığı"
_DRAW = "maçın berabere bitme olasılığı"
_WINNER = "bir tarafın kazanma olasılığı"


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
    """Return measured inputs for the writer, never a ready-to-store explanation."""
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
    facts: dict[str, str] = {}
    kind = rule["kind"]
    if kind in ("team_goals", "total_goals"):
        side = rule.get("side")
        expected = [forecast.get("expected_home"), forecast.get("expected_away")]
        if side:
            idx = 0 if side == "home" else 1
            expected = [expected[idx]]
        if all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0 for x in expected):
            subject = names[idx] if side else "Maç toplamı"
            facts[f"{subject} beklenen gol"] = _number(sum(expected), 2)
    elif kind == "btts":
        matrix = forecast["score_matrix"]
        for name, blank in zip(names, (sum(matrix[0]), sum(line[0] for line in matrix))):
            facts[f"{name} gol atma olasılığı"] = f"%{_number(100 * (1 - blank))}"
    elif kind == "result":
        for idx, name in enumerate(names, 1):
            mean = sum(row[idx] * row[0] for row in support + risk)
            facts[f"{name} beklenen gol"] = _number(mean, 2)
    elif kind == "double_chance":
        if rule["outcome"] == "12":
            facts[_DRAW] = f"%{_number(100 * sum(p for p, _, _ in risk))}"
        labels = (f"{home} galibiyeti", "beraberlik", f"{away} galibiyeti")
        for code, label in zip("1X2", labels):
            if code in rule["outcome"]:
                mass = sum(p for p, h, a in support if ("1" if h > a else "X" if h == a else "2") == code)
                facts[label] = f"%{_number(100 * mass)}"
    facts["seçimin gerçekleşme olasılığı"] = f"%{_number(100 * sum(p for p, _, _ in support))}"
    facts["seçimi destekleyen en olası skor"] = f"{win[1]}-{win[2]}"
    facts["seçimi bozan en olası skor"] = f"{lose[1]}-{lose[2]}"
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
                label = f"{names[idx]} maçlarında {phrases[idx]}"
            else:
                label = f"{names[idx]} {phrases[idx]}"
            details.append((hits, len(scores), label))
        if details and sum(h for h, _, _ in details) * 2 > sum(n for _, n, _ in details):
            for hits, size, label in details:
                facts[f"Son maçlarda {label}"] = f"{hits}/{size}"
    return facts


_FIGURE = re.compile(r"%?\d+(?:[.,]\d+)?(?:[-–/]\d+)?%?")


def _figures(text: str) -> set[str]:
    """Treat decimal commas and points alike. Keep scores and percentages distinct."""
    text = re.sub(r"\byüzde\s+(?=\d)", "%", text, flags=re.I)
    # Normalize only counts in a match sample, never a score or a team name.
    text = re.sub(
        r"\b(üç|dört|beş)(?=\s+(?:maç|karşılaşma)\w*\b)",
        lambda m: {"üç": "3", "dört": "4", "beş": "5"}[m[1].lower()], text, flags=re.I,
    )
    text = re.sub(
        r"\b(maçının|maçın|karşılaşmasının|karşılaşmanın)\s+(üçünde|dördünde|beşinde)\b",
        lambda m: m[1] + " " + {"üçünde": "3'ünde", "dördünde": "4'ünde", "beşinde": "5'inde"}[m[2].lower()],
        text, flags=re.I,
    )
    # "son 5 maçın 4'ünde" is the same statistic as 4/5.
    text = re.sub(
        r"\b(?:son\s+)?(\d+)\s+(?:maç(?:ın|ta|tan|ında|ının|ından)|karşılaşma(?:nın|sının|da|dan))"
        r"\s+(\d+)(?=[’'‘]|[ıuiü]nd[ae]\b|\s+(?:tanes|kez))",
        r"\2/\1", text, flags=re.I,
    )
    text = re.sub(
        r"\b(?:son\s+)?(3|4|5|üç|dört|beş)\s+maç(?:ı?n?ın|ında|ta|ının|ın)?\s+(?:da\b|tamamında|hepsinde)",
        lambda m: "/".join([{"üç": "3", "dört": "4", "beş": "5"}.get(m[1], m[1])] * 2),
        text, flags=re.I,
    )
    values = set()
    for token in _FIGURE.findall(text.replace("% ", "%")):
        number = token.strip("%").replace(",", ".").replace("–", "-")
        if "." in number:
            number = number.rstrip("0").rstrip(".")
        values.add(("%" if "%" in token else "") + number)
    return values


def nvidia_match_facts(facts: dict[str, str], rule: dict[str, Any] | None = None) -> dict[str, str]:
    """Limit the writing prompt to statistics relevant to the selected market."""
    # A goals pick needs only its own expectation and the outcome probability.
    # Keep unrelated scores and form percentages out of a short explanation.
    if any(label.endswith("beklenen gol") for label in facts):
        result = {k: v for k, v in facts.items() if k.endswith("beklenen gol") or k == "seçimin gerçekleşme olasılığı"}
        if rule and rule.get("kind") in ("team_goals", "total_goals"):
            expected = next(v for k, v in result.items() if k.endswith("beklenen gol"))
            value = float(expected.replace(",", "."))
            line = rule["line"]
            aligned = value < line if rule["outcome"] == "alt" else value > line
            if aligned:
                sign = "<" if value < line else ">"
                result["gol beklentisi ve pazar sınırı"] = f"{expected} {sign} {_number(line)}"
            else:
                # A distribution can favour an outcome even if its mean does not.
                result = {k: v for k, v in result.items() if not k.endswith("beklenen gol")}
        return result
    return _form_frequencies(facts)


def _form_frequencies(facts: dict[str, str]) -> dict[str, str]:
    result = {}
    for label, value in facts.items():
        if label.startswith("Son maçlarda ") and re.fullmatch(r"[0-5]/[3-5]", value):
            hits, size = map(int, value.split("/"))
            count = {3: "üç", 4: "dört", 5: "beş"}[size]
            label = f"Son {count} maçta gerçekleşme sıklığı — " + label.removeprefix("Son maçlarda ")
            value = "%" + _number(100 * hits / size).removesuffix(",0")
        result[label] = value
    return result


def writing_focus(
    facts: dict[str, str], rule: dict[str, Any] | None, counts: dict[str, int],
) -> tuple[str, dict[str, str]]:
    """Choose a verifiable angle, never words to insert in the model's prose."""
    rule = rule or {}
    kind = rule.get("kind")
    base = nvidia_match_facts(facts, rule)
    choices = []
    form = []
    for label, value in facts.items():
        if label.startswith("Son maçlarda ") and re.fullmatch(r"[0-5]/[3-5]", value):
            hits, size = map(int, value.split("/"))
            if hits / size >= 0.75:
                form.append((hits / size, size, label, value))
    if form:
        rate, size, label, value = max(form)
        topic = "son maçlardaki eğilim"
        if kind == "team_goals":
            topic = "rakip savunma" if "yedi" in label or "yemedi" in label else "takımın gol üretimi"
        elif kind == "double_chance":
            if rule.get("outcome") == "12":
                topic = "beraberlik olmadan biten maçlar"
            else:
                topic = "galibiyet hasreti" if "kazanamadı" in label else "yenilmezlik serisi"
        choices.append((0 if rate == 1 else 2, topic, {label: value}))
    if kind == "btts":
        scoring = {k: v for k, v in facts.items() if k.endswith("gol atma olasılığı")}
        if len(scoring) == 2:
            choices.append((1, "iki takımın ayrı ayrı gol bulma şansı", scoring))
    if kind == "double_chance":
        outcomes = {k: v for k, v in facts.items() if k.endswith("galibiyeti") or k == "beraberlik"}
        if len(outcomes) == 2:
            choices.append((1, "çifte şansı oluşturan iki sonuç", outcomes))
    if "gol beklentisi ve pazar sınırı" in base:
        expected = {k: v for k, v in base.items() if k.endswith("beklenen gol") or "pazar sınırı" in k}
        topic = "takımın gol beklentisi" if kind == "team_goals" else "toplam gol beklentisi"
        choices.append((1, topic, expected))
    score = "seçimi destekleyen en olası skor"
    # A single score is only a scenario. Never discard stronger evidence
    # just because a different fixture has already used its type of statistic.
    if score in facts and not choices:
        choices.append((3, "olası skor senaryosu (ev sahibi önce)", {score: facts[score]}))
    if not choices:
        return "seçime özgü model verisi", base
    # Prefer a strong signal, but alternate sources when several fixtures
    # share the same market. Never count a different team name as a new angle.
    def family(item):
        _, topic, data = item
        if any(key.startswith("Son maçlarda ") for key in data):
            return "recent"
        if "gol beklentisi ve pazar sınırı" in data:
            return "expectation"
        return topic

    best = min(choices, key=lambda item: (item[0] + 3 * counts.get(family(item), 0), item[0]))
    _, topic, selected = best
    counts[family(best)] = counts.get(family(best), 0) + 1
    return topic, selected


def writing_brief(candidate: dict[str, Any], topic: str, facts: dict[str, str]) -> dict[str, Any]:
    """Supply facts and an open question to the writer. No suggested answer."""
    rule = candidate.get("settlement") or {}
    market = candidate["market"]
    if rule.get("kind") == "double_chance":
        market = {"1X": "Ev sahibi yenilmez", "X2": "Deplasman takımı yenilmez",
                  "12": "Maç berabere bitmez"}.get(rule["outcome"], market)
    if any(k.startswith("Son maçlarda ") for k in facts):
        label, ratio = next(iter(facts.items()))
        hits, games = ratio.split("/")
        facts = {"İncelenen son maç sayısı": games, "Olay": label.removeprefix("Son maçlarda "),
                 "Olayın görüldüğü maç sayısı": hits}
        # At the 75% floor partial runs can only be 3/4 or 4/5.
        frequency = "tamamında" if hits == games else f"{hits}’ünde"
        if hits == games and rule.get("outcome") == "12":
            frequency = "hiçbirinde"
        question = f"'{facts['Olay']}' verisini 'son {games} maçının {frequency}' ifadesiyle anlat. "
        if rule.get("kind") == "btts":
            club, _, event = facts["Olay"].partition(" maçlarında ")
            question = (
                f"Yalnız {club} takımının son {games} maçının {frequency} şu olay görüldü: {event}. "
                f"Önce {club} adını yaz. Maç sayısını ve sıklığı rakamla ver. "
                "Bugünkü rakibin adını veya geçmiş rakiplerle ilgili çıkarım ekleme."
            )
        elif rule.get("kind") == "total_goals":
            club, _, event = facts["Olay"].partition(" maçlarında ")
            question = (
                f"Yalnız {club} adını an. '{event}' bilgisini 'son {games} maçının {frequency}' "
                "ifadesiyle ver. Gol sınırını yalnız bir kere yaz. İkinci bir açıklama ekleme. "
                "Bahis adını tekrarlama, ek yorum yapma."
            )
            if hits == games:
                question = (
                    f"Yalnız {club} adını yaz. Takım adını iyelik ekiyle kullan. "
                    f"'Son {games} maçının tamamında' ve '{event}' bilgilerini bir araya getir. "
                    "Goller maç toplamıdır. Gelecekle ilgili tahmin ekleme."
                )
        elif rule.get("kind") == "double_chance" and rule.get("outcome") == "12":
            club = facts["Olay"].removesuffix(" berabere kalmadı")
            question = (
                f"{club} takımının oynadığı son {games} maçın {frequency} bir taraf kazandı. Sayıları rakamla yaz. "
                "Takım adından sonra 'takımının oynadığı' kullan. Cümleyi 'bir kazanan çıktı' diye bitir. Kazananın hangi takım olduğunu varsayma."
            )
            if hits == games:
                question = (
                    f"{club} takımının son {games} maçının hiçbirinde beraberlik görülmedi. "
                    f"Yalnız {club} adını iyelik ekiyle kullan. 'Son {games} maçının tamamında' "
                    "ifadesinden sonra bir kazanan çıktığını belirt. Aynı bilgiyi ikinci kez anlatma. "
                    "Takımın hepsini kazandığını söyleme."
                )
        elif rule.get("kind") == "team_goals":
            question = (
                f"'{facts['Olay']}' bilgisini tek takıma ait bir seri olarak anlat. "
                f"Önce takımı, ardından 'son {games} karşılaşmasının {frequency}' ifadesini kullan. Gol sayısını yazıyla ver. "
                "En fazla veya en az ifadesini aynen koru. Attığı ve yediği golleri karıştırma."
            )
        elif label.endswith(" yenilmedi") and hits == "4" and games == "5":
            club = facts["Olay"].removesuffix(" yenilmedi")
            question = (
                f"{club} son 5 karşılaşmanın 4’ünde yenilmedi. Bunu yenilgisiz sahadan ayrılma "
                "üzerinden anlat. Takımın yalnız verilen adını kullan. Kupa veya lig bilgisi ekleme. "
                "Sayıları rakamla yaz, galibiyet sayısı çıkarma."
            )
        elif label.endswith(" kazanamadı"):
            club = facts["Olay"].removesuffix(" kazanamadı")
            question += (
                f"Her cümlede {club} adını ve galibiyet alamadığını belirt. "
                "Yalnızca bu takımın serisini yaz. Bugünkü rakibi ekleme, nedensellik kurma."
            )
        else:
            question += "Hangi takımın ne yaptığını belirt. Yalnızca verilen istatistiği açıkla."
    elif topic == "takım gol aralığı":
        event, probability = next(iter(facts.items()))
        question = (f"{event} için hesaplanan olasılık {probability}. Takım adıyla başla. "
                    "Yalnız bu takımın atacağı gol sayısını anlat. Yüzdeyi rakamla sonda ver.")
    elif topic == "gol aralığı":
        event, probability = next(iter(facts.items()))
        question = (
            f"'{probability} olasılıkla' diye başla. {candidate['match']} maçında "
            f"'{event}' beklendiğini belirt. '{event}' ifadesini bölmeden rakamla yaz. "
            "İki takımın adını da kullan. Yüzdenin ne demek olduğunu tanımlama."
        )
    elif "gol beklentisi ve pazar sınırı" in facts:
        label, expectation = next((k, v) for k, v in facts.items() if k.endswith("beklenen gol"))
        subject = label.removesuffix(" beklenen gol")
        target = "iki takımın toplam gol beklentisini" if subject == "Maç toplamı" else f"{subject} için gol beklentisini"
        line = _number(rule["line"])
        direction = "altında" if rule["outcome"] == "alt" else "üzerinde"
        question = (
            f"{candidate['match']} karşılaşmasında {target} {line} gol eşiğiyle karşılaştır. "
            f"İki takım için toplam {expectation} gol bekleniyor. Bu değerin "
            f"{line} gol sınırının {direction} kaldığını tek yüklemle açıkla. İki takımın da adını yaz. "
            "Beklentinin kime ait olduğunu açıkça belirt. Seçimle ilgili ek yorum yapma."
        )
        if rule.get("kind") == "team_goals":
            question = (
                f"'{subject} için' diye başla. Bu takımın beklenen gol sayısını {expectation} olarak ver. "
                f"Bu değerin {line} gol sınırının {direction} olduğunu açıkla. "
                "Rakibin adını ekleme. Maç henüz oynanmadı."
            )
    elif topic == "beraberlik riski" and _WINNER in facts:
        question = (
            f"Cümleye ev sahibiyle başla ve iki takımı da an. {candidate['match']} maçının "
            "iki olasılığını isim cümlesinde karşılaştır. "
            f"İlk özne 'beraberlik ihtimali', değeri {facts[_DRAW]}. "
            f"İkinci özne 'bir tarafın kazanma şansı', değeri {facts[_WINNER]}. "
            "İki takımın adını yaz. İlk yüzdeden sonra virgül koy. 'İse' ikinci özneden sonra gelsin."
        )
    elif topic == "beraberlik riski":
        question = (
            f"Beraberliğe ayrılan {facts[_DRAW]} payın {candidate['match']} için anlamını açıkla. "
            "Önce kazanan çıkması beklentisini belirt, ardından modelin beraberlik yüzdesini ver. "
            "İki takımın adını yaz. Kazanan takımı tahmin etme, ek sayı hesaplama."
        )
    elif topic == "karşılıklı gol":
        question = (
            f"{candidate['match']} maçında karşılıklı gol ihtimalini {facts[_BOTH_SCORE]} "
            "olarak yorumla. İki takımın adını yaz. Terimi tanımlama. Yüzdeye ek getirme."
        )
    elif topic.startswith("iki takım"):
        question = (
            "'Karşılıklı gol beklentisini destekleyen gol atma ihtimali' anlamında bir giriş yaz. "
            "Önce ev sahibi için kendi yüzdesini ver, virgülden sonra deplasman takımı için kendi yüzdesini ver. "
            "Ortak olasılık hesaplama. Cümleyi ikinci yüzdeyle bitir."
        )
    elif topic == "yenilmeme":
        question = ("Takımın bu maçtan yenilmeden ayrılma olasılığını tek yüzdeyle açıkla. "
                    "Takımın adı ve 'için' ile başla. Yenilmeme veya kaybetmeme ifadesini kullan. "
                    "Rakibe geçmiş sonuç atfetme. Cümleyi yüzdeyle bitir.")
    elif topic.startswith("çifte şans"):
        pairs = " ve ".join(f"{label} ({value})" for label, value in facts.items())
        question = (
            f"{pairs} olasılıklarını tam bu sırayla aynı cümlede ver. "
            "Yalnızca bu iki yüzdeyi % işaretiyle aynen yaz. Toplam hesaplama. "
        )
        if rule.get("outcome") == "12":
            question += (
                "Cümleye 'Galibiyet olasılığı' veya 'Kazanma şansı' ile başla. "
                "Önce ev sahibinin, sonra deplasman takımının adını ve kazanma şansını ver. "
                "Yabancı takım adlarına ek getirmeden 'için' edatını kullan. "
                "Cümleyi ikinci takımın yüzdesiyle bitir. Ek sonuç cümleciği yazma."
            )
        else:
            question += (
                "Takım adıyla birlikte kazanma şansını ve maçın berabere bitme ihtimalini "
                "doğrudan karşılaştır. Puan, iki sonuç ve iki durum ifadelerini kullanma. Son yüzdeden hemen sonra nokta koy. "
                "Stadyum, şehir veya saha bilgisi ekleme. Maç henüz başlamadı."
            )
    elif topic.startswith("olası skor"):
        question = (f"Her cümlede {facts['seçimi destekleyen en olası skor']} skorunu rakamla yaz. "
                    "Bu skorun seçimle nasıl örtüştüğünü koşullu anlat.")
    else:
        question = "Bu veri maçtaki tercihi neden destekliyor?"
    return {"Maç": candidate["match"], "Seçim": market, "İstatistik": facts, "Soru": question}


def writing_plan(
    candidate: dict[str, Any], evidence: dict[str, str], counts: dict[str, int],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Bind each sentence to its own evidence in a single isolated model request."""
    rule = candidate.get("settlement")
    topic, primary = writing_focus(evidence, rule, counts)
    brief = writing_brief(candidate, topic, primary)
    # A second measured signal reduces correlated mistakes across all three
    # fields. A lone hypothetical score must not displace measured evidence.
    remaining = {k: v for k, v in evidence.items() if k not in primary and "skor" not in k}
    second_topic, secondary = writing_focus(remaining, rule, {})
    topics = [(topic, primary)]
    if second_topic != "seçime özgü model verisi" and secondary:
        topics.append((second_topic, secondary))
    if (
        rule and rule.get("kind") == "total_goals"
        and rule.get("outcome") in ("alt", "üst") and "line" in rule
        and rule["line"] % 1 == 0.5 and "seçimin gerçekleşme olasılığı" in remaining
    ):
        # The score matrix already measures this exact half-goal event.
        # The mean alone does not say how often the total stays in that range.
        under = rule["outcome"] == "alt"
        goals = int(rule["line"]) + int(not under)
        event = f"toplam {'en fazla' if under else 'en az'} {goals} gol"
        topics.append(("gol aralığı", {event: remaining["seçimin gerçekleşme olasılığı"]}))
    if (rule and rule.get("kind") == "team_goals" and rule.get("outcome") in ("alt", "üst")
            and rule.get("side") in ("home", "away") and rule.get("line", 0) % 1 == 0.5
            and "seçimin gerçekleşme olasılığı" in evidence and len(topics) < 3
            and " – " in candidate["match"]):
        team = candidate["match"].split(" – ")[int(rule["side"] == "away")]
        under = rule["outcome"] == "alt"
        bound = int(rule["line"]) + int(not under)
        if bound > 0:
            event = f"{team} için {'en fazla' if under else 'en az'} {bound} gol atma olasılığı"
            topics.append(("takım gol aralığı", {event: evidence["seçimin gerçekleşme olasılığı"]}))
    if (rule and rule.get("kind") == "btts" and rule.get("outcome") == "yes"
            and "seçimin gerçekleşme olasılığı" in remaining):
        topics.append(("karşılıklı gol", {_BOTH_SCORE: remaining["seçimin gerçekleşme olasılığı"]}))
    if rule and rule.get("kind") == "double_chance" and rule.get("outcome") == "12" and _DRAW in remaining:
        # Use both complementary masses from the score matrix. A draw
        # percentage on its own left the writer to infer the winning event.
        contrast = {_DRAW: remaining[_DRAW]}
        if "seçimin gerçekleşme olasılığı" in remaining:
            contrast[_WINNER] = remaining["seçimin gerçekleşme olasılığı"]
        topics.append(("beraberlik riski", contrast))
    if (rule and rule.get("kind") == "double_chance" and rule.get("outcome") in ("1X", "X2")
            and "seçimin gerçekleşme olasılığı" in remaining and len(topics) < 3):
        club = next((k.removesuffix(" galibiyeti") for k in evidence if k.endswith(" galibiyeti")), "")
        if club:
            topics.append(("yenilmeme", {club + " yenilmeme olasılığı": remaining["seçimin gerçekleşme olasılığı"]}))
    if len(topics) == 1:
        return brief, [primary] * 3
    if len(topics) == 2:
        topics.append(topics[0])
    context = {"Maç": brief["Maç"], "Seçim": brief["Seçim"]}
    for rank, (field_topic, source) in enumerate(topics, 1):
        task = writing_brief(candidate, field_topic, source)
        context[f"gerekce_{rank}"] = {key: task[key] for key in ("İstatistik", "Soru")}
    return context, [source for _, source in topics]


def evidence_angle(source: dict[str, str]) -> str:
    """Classify the verified fact used by one reply, independently of wording."""
    if "gol beklentisi ve pazar sınırı" in source or "Maç toplamı beklenen gol" in source:
        return "goal_mean"
    if any(k.endswith(" yenilmeme olasılığı") for k in source):
        return "unbeaten"
    if _DRAW in source:
        return "draw_risk"
    if any(k.startswith(("toplam en fazla ", "toplam en az ")) for k in source):
        return "goal_range"
    if any(k.startswith("Son maçlarda ") for k in source):
        return "form"
    if _BOTH_SCORE in source:
        return "joint_scoring"
    if any(" için en " in k and k.endswith("gol atma olasılığı") for k in source):
        return "team_range"
    if any(k.endswith("gol atma olasılığı") for k in source):
        return "scoring"
    if any(k.endswith("galibiyeti") for k in source):
        return "outcomes"
    if "seçimi destekleyen en olası skor" in source:
        return "score"
    return ""


def pair_writing_plans(picks: list[tuple[dict, dict]], legs: int) -> list[tuple[dict, list[dict]]]:
    """Allocate the evidence for the first field before any writing call.

    Keep the best assignment per set of angles in each coupon. Two assignments
    with the same set have the same effect on the other coupon's diversity.
    """
    counts = {}
    plans = [writing_plan(candidate, facts, counts) for candidate, facts in picks]

    def assignments(group):
        states = {frozenset(): (0, ())}
        for _, sources in group:
            following = {}
            for used, (cost, order) in states.items():
                for i, source in enumerate(sources):
                    angle = evidence_angle(source)
                    if angle in {"goal_mean", "goal_range"} and angle in used:
                        continue
                    key = used | {angle} if angle else used
                    # A directly measured event is more informative than
                    # comparing a mean with a line. Prefer it when available.
                    penalty = 3 if angle == "goal_mean" and any(
                        evidence_angle(s) in ("goal_range", "team_range") for s in sources
                    ) else 0
                    option = (cost + i + penalty, order + (i,))
                    if key not in following or option < following[key]:
                        following[key] = option
            states = following
        return states

    first, second = assignments(plans[:legs]), assignments(plans[legs:])
    if not first or not second:
        # The actual wording checks still decide whether a coupon can be saved.
        return plans
    _, _, _, indices = min(
        (-len(a) - len(b), -len(a | b), ca + cb, ia + ib)
        for a, (ca, ia) in first.items() for b, (cb, ib) in second.items()
    )
    for (brief, sources), index in zip(plans, indices):
        if not index:
            continue
        # Move only questions and their evidence, never returned prose or ranks.
        field = f"gerekce_{index + 1}"
        brief["gerekce_1"], brief[field] = brief[field], brief["gerekce_1"]
        sources[0], sources[index] = sources[index], sources[0]
    return plans


def reason_pattern(reason: str, fixture: str) -> tuple[str, ...]:
    """Ignore substituted names, figures, possessives and punctuation."""
    def fold(text: str) -> str:
        return re.sub(r"\butd\b", "united", text.lower().replace("i̇", "i"))

    text = fold(reason)
    teams = [fold(name.strip()) for name in re.split(r"\s+[–—-]\s+", fixture) if name.strip()]
    for team in sorted(teams, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(team)}(?!\w)(?:[’']\w+)?", " takımadı ", text)
    text = re.sub(r"takımadı(?:\s+(?:(?:ile|ve|[–—-])\s+)?takımadı)+", "takımadı", text)
    text = re.sub(r"%?\d+(?:[.,:/–-]\d+)*%?(?:[’']\w+)?", " sayı ", text)
    # Short probability statements otherwise evade the seven-word similarity check.
    text = re.sub(r"\btakımadı\s+united\b", "takımadı", text)
    if re.fullmatch(
        r"\s*takımadı\s+için\s+(?:bu maçtan )?(?:yenilmeden ayrılma|yenilmeme|kaybetmeme) "
        r"(?:olasılığı|ihtimali|şansı)\s+sayı\s*\.?\s*", text
    ):
        return ("takımadı", "için", "yenilmeme", "olasılığı", "sayı")
    return tuple(re.findall(r"\w+", text))


def repeated_pattern(pattern: tuple[str, ...], previous: list[tuple[str, ...]]) -> bool:
    """Catch the same sentence with a different fixture or a minor word edit."""
    return any(
        pattern == other or (
            min(len(pattern), len(other)) >= 7
            and (
                pattern[:9] == other[:9]
                or (pattern[-4:] == other[-4:] and pattern[-1] not in {"sayı", "takımadı"})
                or SequenceMatcher(None, other, pattern, autojunk=False).ratio() >= 0.80
                or (
                    pattern[:4] == other[:4] and pattern[-1] == other[-1]
                    and SequenceMatcher(None, other[4:-1], pattern[4:-1], autojunk=False).find_longest_match().size >= 4
                )
            )
        )
        for other in previous
    )


def _check_team_percentages(reason: str, percentages: dict[str, str]) -> None:
    """Require the two percentages in the order of their corresponding clubs."""
    mentions = []
    for club, percentage in percentages.items():
        name = re.search(rf"(?<!\w){re.escape(club)}(?!\w)", reason, re.I)
        if not name:
            raise ValueError("İki olasılık da takım adlarıyla belirtilmeli.")
        mentions.append((name.start(), _figures(percentage)))
    values = [_figures(m[0]) for m in re.finditer(
        r"(?:%\s*|yüzde\s+)\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?%", reason, re.I
    )]
    if len(values) != 2 or [v for _, v in sorted(mentions)] != values:
        raise ValueError("Yüzdeler ilgili takımlarla eşleşmiyor.")


def checked_coupon_reason(value: Any, candidate: dict[str, Any], facts: dict[str, str]) -> str:
    """Validate the supplied prose without rewriting it or inventing missing text."""
    reason = value.strip() if isinstance(value, str) else ""
    market = candidate["market"]
    if not reason:
        raise ValueError("NVIDIA seçim gerekçesi göndermedi.")
    if not 35 <= len(reason) <= 300:
        raise ValueError(f"Gerekçe {len(reason)} karakter. 35–300 karakter olmalı.")
    if not turkish_commentary(reason, {"medium": [{"reason": reason, "market": market}]}):
        raise ValueError("Gerekçe Türkçe dil veya futbol terimi kontrolünden geçmedi.")
    text = reason.lower().replace("i̇", "i")
    if re.search(r"\b(?:diye bit\w*|şeklinde yaz\w*|cümleyi|talimat\w*|yüzde (?:on|yirmi|otuz|kırk|elli|altmış|yetmiş|seksen|doksan))\b", text):
        raise ValueError("Gerekçede yazım talimatı veya yazıyla aktarılan yüzde var.")
    if len(re.findall(r"\ben (?:az|fazla)\s+(?:\d+|bir|iki|üç|dört|beş)\b", text)) > 1:
        raise ValueError("Gol sınırı aynı cümlede tekrarlanıyor.")
    if re.search(r"\b(?:stadyum\w*|statta|stadı\w*|stadium)\b", text):
        raise ValueError("Maç verilerinde stadyum bilgisi yok.")
    # The final nonzero units digit determines the Turkish genitive.
    # Multiples of ten depend on earlier digits, so leave those alone.
    genitive = dict(zip("123456789", ("in", "nin", "ün", "ün", "in", "nın", "nin", "in", "un")))
    for club in candidate.get("match", "").split(" – "):
        expected_suffix = genitive.get(club[-1:])
        if not expected_suffix:
            continue
        suffix = re.search(rf"(?<!\w){re.escape(club)}['’](n?[ıiuü]n)\b", reason, re.I)
        if suffix and suffix[1].lower() != expected_suffix:
            raise ValueError("Sayıyla biten takım adının Türkçe eki hatalı.")
    # Numeric validation alone accepts literal translations such as
    # “kazanma ihtimali %74,5 olarak karşılanır”. Reject the original
    # draft across all three ranks, never silently rewrite it as a pass.
    if re.search(
        r"\bolarak\s+(?:karşılan|karşımıza\s+çık)\w*"
        r"|(?:\b(?:olasılı[kğ]|ihtimal)\w*|%\s*\d+)[^.!?]*\bolarak\s+(?:gerçekleş|yansıtıl)\w*"
        r"|\bmodel\s+beraberliğe\s+%[^.!?]+%\d+(?:,\d+)?\.$"
        r"|,\s*ise\b|\bise\s*,"
        r"|['’]n?[ıiuü]n son \d+ maçının \d+['’]\w+ berabere kalmadı\b"
        r"|\bolasılı(?:k|ğ)\w*\s+(?:ihtimal|olasılı[kğ])\w*"
        r"|\bihtimal\w*\s+(?:olasılı[kğ]|ihtimal)\w*",
        text,
    ):
        raise ValueError("Olasılık ifadesinde Türkçe anlatım bozukluğu var.")
    if re.search(r"^(?:[-*•#]|[0-9]+[.)]\s)|[.!?]\s+\S|[\r\n]", text):
        raise ValueError("Gerekçe tek bir düz cümle olmalı.")
    if re.search(
        r"\b(?:maçta|maçında|karşılaşmada|karşılaşmasında)\s+(?:\d+|üç|dört|beş)['’‘]?[ıiuü]nd[ae]\b"
        r"|\boyun(?:u|un|unda|larında|lar|dan|da)?\b|\bbu tercih doğrudan bu istatistiğe\b"
        r"|\b(?:galibiyet[iı]?|beraberlik)\b[^.!?]*\boranında puan (?:al|kazan)"
        r"|\b(?:seçimi|tercihi)\b.*\b(?:olasılığ|ihtimal|değerlendirilme)\w*.*\bdestekle"
        r"|\bmaç toplamı beklenen gol\b|\b\d+,\d+\s+(?:üzerinde|altında)\s+bir tahmin\b"
        r"|\bbeklenen toplam gol\b[^.!?]*\bolarak tahmin edilir\b"
        r"|\b(?:ifadesiyle ifade|bu yüzde|bu oran) (?:edil\w*|karşılıklı gol ifadesi\w*)\b"
        r"|\bmaçında\b[^.!?]*\bher birinde\b|\bdörtünde\b"
        r"|\b(maç|gol|takım|için|ve|bu)\s+\1\b",
        text,
    ):
        raise ValueError("Türkçe anlatım veya maç sayısının çekimi hatalı.")
    if (
        reason == candidate.get("reason")
        or "otomatik tamam" in text
        or re.search(r"\b(?:garanti|kesin kazan|banko|risksiz|evidence_id|candidate_id)", text)
    ):
        raise ValueError("Özgün ve kesinlik iddiası taşımayan bir gerekçe gerekli.")
    # Only numbers belonging to this candidate may appear. Odds, team numbers,
    # market lines and a contrary score are not evidence in favour of a pick.
    support = set()
    allowed = _figures(market + " " + candidate.get("match", ""))
    for label, fact in (facts | _form_frequencies(facts)).items():
        numbers = _figures(fact)
        allowed.update(numbers)
        if "bozan" not in label and "pazar sınırı" not in label:
            support.update(numbers)
    rule = candidate.get("settlement") or {}
    cited = _figures(reason)
    if set(facts) == {"seçimi destekleyen en olası skor", "seçimin gerçekleşme olasılığı"}:
        score = facts["seçimi destekleyen en olası skor"]
        probability = facts["seçimin gerçekleşme olasılığı"]
        if (probability not in reason or score not in reason or reason.index(score) < reason.index(probability)
                or "gol" not in text or not re.search(r"\b(?:örnek\w*|senaryo\w*|uygun|uyan|uyumlu)\b", text)
                or re.search(r"%[\d,]+\s+(?:olasılıkla|ihtimalle)\s+\d+-\d+", text)):
            raise ValueError("Gol seçiminin olasılığı ve örnek skor ayrı açıklanmalı.")
    if rule.get("kind") == "double_chance" and rule.get("outcome") in ("1X", "X2"):
        if re.search(r"\bkarşılaştır(?:ır|ıyor|mak|ılır)\b", text):
            raise ValueError("Karşılaştırma talimatı gerekçe olarak kullanılamaz.")
        for team in candidate.get("match", "").split(" – "):
            if team and re.search(
                rf"(?<!\w){re.escape(team)}(?:\s+United)?\s+(?:bu (?:maçtan|maçta|karşılaşmadan) )?"
                r"(?:kazanma|yenilmeme|kaybetmeme|yenilmeden ayrılma|puan alma) (?:şansı|olasılığı|ihtimali)",
                reason, re.I
            ):
                raise ValueError("Takım adında tamlayan eki veya için eksik.")
        if re.search(r"\bbu durum\b.*\bpuan alma şansını artır", text):
            raise ValueError("Geçmiş seriden puan şansının arttığı çıkarılamaz.")
    if rule.get("kind") == "team_goals":
        for event in facts:
            if event.startswith("Son maçlarda "):
                for bound in ("en fazla", "en az"):
                    if bound in event and bound not in text:
                        raise ValueError("Takım gol serisindeki alt veya üst sınır korunmalı.")
    for event in facts:
        if " için en " in event and event.endswith("gol atma olasılığı"):
            team, bound = event.removesuffix(" atma olasılığı").split(" için ", 1)
            if not (re.search(rf"(?<!\w){re.escape(team)} için {re.escape(bound)} atma (?:olasılığı|ihtimali|şansı)", reason, re.I)
                    and _figures(facts[event]) <= cited):
                raise ValueError("Takım, gol sınırı ve olasılığı birlikte belirtilmeli.")
        if event.endswith(" yenilmeme olasılığı"):
            club = event.removesuffix(" yenilmeme olasılığı")
            if not (re.search(rf"(?<!\w){re.escape(club)}(?!\w)", reason, re.I)
                    and re.search(r"\b(?:yenilme(?:me|den|z)|kaybetme(?:me|den|z))", text)
                    and _figures(facts[event]) <= cited):
                raise ValueError("Yenilmeme olasılığı doğru takım ve yüzdeyle belirtilmeli.")
        if event.startswith(("toplam en fazla ", "toplam en az ")):
            # Accept natural Turkish word order, while still requiring the
            # exact bound for the match total, never an individual club.
            bound = re.escape(event.removeprefix("toplam ").removesuffix(" gol"))
            interval = (
                rf"\b(?:toplam(?:da)? {bound} gol|toplam gol sayısı(?:nın)? {bound}"
                rf"|(?:maçta|maçında|karşılaşmada|karşılaşmasında) {bound} gol)\b"
            )
            if not re.search(interval, text) or re.search(r"\bgol (?:at(?!ıl)|ye|bul|kaydet)\w*", text):
                raise ValueError("Gol aralığı ve olasılığı birlikte belirtilmeli.")
    if rule.get("kind") == "total_goals" and any(k.startswith("Son maçlarda ") for k in facts):
        for label in facts:
            if label.startswith("Son maçlarda ") and " maçlarında toplam " in label:
                club = label.removeprefix("Son maçlarda ").split(" maçlarında toplam ")[0]
                if not re.search(rf"(?<!\w){re.escape(club)}(?!\w)", reason, re.I):
                    raise ValueError("Son maç verisi ilgili takımın adıyla belirtilmeli.")
                if any(re.search(rf"(?<!\w){re.escape(other)}(?!\w)", reason, re.I)
                       for other in candidate.get("match", "").split(" – ") if other and other != club):
                    raise ValueError("Tek takımın son maçları iki takımın karşılaşmaları gibi anlatılamaz.")
        individual = re.sub(
            r"\b(?:iki takımın|(?:ile|ve) rakip takımın) attığı toplam gol\b", "toplam gol", text
        )
        if re.search(r"\b(?:attı\w*|yedi\w*|kaydetti\w*|gol buldu\w*)\b", individual):
            raise ValueError("Maçtaki toplam gol sayısı tek takımın golü gibi anlatılamaz.")
    if rule.get("kind") == "double_chance" and any(k.endswith("galibiyeti") for k in facts):
        if re.search(r"\bpuan (?:getirdi|aldı|kazandı|kazandırdı|çıkardı)\b", text):
            raise ValueError("Oynanmamış maçta puan kazanılmış gibi anlatılamaz.")
        if "beraberlik" in facts and re.search(r"%\d+(?:,\d+)? ise\b", text):
            raise ValueError("İse bağlacı ikinci olasılıktan önce gelmeli.")
        if "beraberlik" in facts and re.search(
            r"\bpuan alabileceği iki sonuç\b|\bbu iki durum\w*|\biki sonuç da bu\b|\bihtimali taşıyor ve\b", text
        ):
            raise ValueError("Çifte şans gerekçesinde bozuk veya tekrarlı Türkçe anlatım.")
        outcomes = {k: v for k, v in facts.items() if k == "beraberlik" or k.endswith("galibiyeti")}
        missing_percentages = [v for v in outcomes.values() if not _figures(v) <= cited]
        if missing_percentages:
            raise ValueError("Çifte şansın iki sonucunu da yüzdeleriyle belirtmek gerekir. "
                             f"Eksik değerler: {', '.join(missing_percentages)}.")
        if rule.get("outcome") == "12" and len(outcomes) == 2:
            _check_team_percentages(reason, {k.removesuffix(" galibiyeti"): v for k, v in outcomes.items()})
            if not re.search(r"\b(?:galibiyet|kazanma|kazanır|kazanabil)\w*", text):
                raise ValueError("Yüzdelerin galibiyet olasılığı olduğu açıklanmalı.")
    if rule.get("kind") in ("total_goals", "team_goals") and "line" in rule:
        threshold = int(rule["line"]) + int(rule["outcome"] == "üst")
        allowed.add(str(threshold))
    # An unbroken streak may also be expressed as "son beş maçtır" or
    # "son 5 karşılaşmada". Do not accept a partial run as a perfect one.
    for label, ratio in facts.items():
        if label.startswith("Son maçlarda ") and ratio in {"5/5", "4/4", "3/3"}:
            n = ratio[0]
            word = {"5": "beş", "4": "dört", "3": "üç"}[n]
            if re.search(rf"\b(?:son\s+)?(?:{n}|{word})\s+(?:maç|karşılaşma)\w*\b", text):
                cited.add(ratio)
                allowed.add(n)
    if candidate.get("probability"):
        allowed.update(_figures(f"%{100 * candidate['probability']:.1f}"))
    if missing := cited - allowed:
        bad = ", ".join(sorted(missing))[:50]
        raise ValueError(f"Gerekçedeki şu değerler maç verisinde doğrulanamadı: {bad}.")
    if not support & cited:
        raise ValueError("Gerekçede seçimi destekleyen doğrulanmış bir sayısal veri yok.")
    if rule.get("kind") in ("total_goals", "team_goals"):
        under = rule["outcome"] == "alt"
        if rule["kind"] == "team_goals" and under and rule.get("line") == 1.5 and re.search(
            r"\bgol(?: atma)? (?:ihtimali|olasılığı|şansı) (?:çok )?(?:az|düşük|zayıf)", text
        ) and not re.search(r"\b(?:ikinci|iki|2) gol", text):
            raise ValueError("Takım 1,5 alt için ilk golün olasılığı çıkarılamaz.")
        below = r"\b(?:alt(?:ı\w*|ta|tan)?|aşağı\w*|düşük\w*|az|aşmıyor|aşmadı\w*|geçmiyor|aşmaz|geçmez|gerisinde|aşmay\w*)\b|<"
        above = (r"\b(?:üst(?:ü\w*|te|ten)?|üzeri\w*|yüksek\w*|fazla|aştı\w*|aşar|aşıyor|geçti\w*|geçiyor"
                 r"|(?:eşiğini|sınırını|çizgisini) (?:aşan|geçen))\b|>")
        opposite = above if under else below
        # "en fazla 3" supports under 3.5; "en az 3" supports over 2.5.
        comparison = text.replace("en fazla ", "alt ").replace("en az ", "üst ")
        if re.search(opposite, comparison):
            raise ValueError("Gerekçenin gol yönü seçimle çelişiyor.")
        if "line" in rule and any(k.endswith("beklenen gol") for k in facts):
            expected = next(v for k, v in facts.items() if k.endswith("beklenen gol"))
            if _figures(expected) & cited:
                value = float(expected.replace(",", "."))
                aligned = value < rule["line"] if under else value > rule["line"]
                if not aligned or not re.search(below if under else above, comparison):
                    raise ValueError("Gol beklentisi ile pazar sınırının yönü doğrulanamadı.")
    if rule.get("kind") == "double_chance":
        if rule.get("outcome") == "12" and re.search(
            r"\bson \d+ maç(?:ın|ının) (?:\d+['’]ünde|tamamında) bir kazanan çıktı", text
        ) and not re.search(r"(?:takımının|['’]n?[ıiuü]n) (?:oynadığı son \d+ maçın|son \d+ maçının)\b", text):
            raise ValueError("Maç serisinde takım adının tamlayan eki eksik.")
        if (rule.get("outcome") == "12"
                and re.search(r"\b(?:kazanan çıktı|bir taraf kazandı|kazanan belli oldu)\b", text)
                and re.search(r"\b(?:beraberlik (?:olmadı|çıkmadı|görülmedi|yaşanmadı)|berabere bitmedi)\b", text)):
            raise ValueError("Kazanan çıktığı ve beraberlik olmadığı aynı bilgiyi tekrarlıyor.")
        if _DRAW in facts and set(facts) <= {_DRAW, _WINNER}:
            draw = re.search(r"\b(?:beraberli[kğ]|berabere)", text)
            winner = re.search(r"\b(?:kazan\w*|galibiyet\w*|berabere bitme[yz]\w*|eşitliğin bozul\w*)\b", text)
            if not draw or not winner:
                raise ValueError("Beraberlik riski ve kazanan çıkması birlikte açıklanmalı.")
            if _WINNER in facts:
                expected = [_figures(facts[_DRAW]), _figures(facts[_WINNER])]
                if winner.start() < draw.start():
                    expected.reverse()
                actual = [_figures(m[0]) for m in re.finditer(
                    r"(?:%\s*|yüzde\s+)\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?%", text
                )]
                if actual != expected:
                    raise ValueError("Beraberlik ve kazanma yüzdeleri ilgili sonuçlarla eşleşmiyor.")
        for label in facts:
            if label.startswith("Son maçlarda ") and label.endswith(" berabere kalmadı"):
                club = label.removeprefix("Son maçlarda ").removesuffix(" berabere kalmadı")
                if not re.search(rf"(?<!\w){re.escape(club)}(?!\w)", reason, re.I) or not re.search(
                    r"\b(?:berabere (?:kalma|bitme|sonuçlanma)|beraberlik(?:le)? (?:olma|çıkma|bitme|yaşanma|görülme|yok)|"
                    r"kazanan\w* (?:belli|çıktı)|bir taraf\w* kazan|galibiyet\w* (?:bitti|sonuçlan))", text
                ):
                    raise ValueError("Beraberliksiz maç sayısı doğru takımla açıklanmalı.")
            if label.startswith("Son maçlarda ") and label.endswith(" kazanamadı"):
                subject = label.removeprefix("Son maçlarda ").removesuffix(" kazanamadı")
                others = [n for n in re.split(r"\s+[–—-]\s+", candidate.get("match", "")) if n and n != subject]
                for mention in re.finditer(rf"\b{re.escape(subject)}\b", reason, re.I):
                    clause = re.split(r"[,;.!?]", reason[mention.end():], maxsplit=1)[0]
                    for team in others:
                        clause = re.split(re.escape(team), clause, flags=re.I)[0]
                    if re.search(r"\b(?:yenilme|mağlup olma|kaybetme|yenilgi almad|mağlubiyet almad)", clause, re.I):
                        raise ValueError("Galibiyetsiz seri yenilmezlik olarak anlatılamaz.")
        side = rule.get("outcome")
        other = {"1X": "X2", "X2": "1X"}.get(side)
        if other and re.search(rf"\b{other}\b", reason, re.I):
            raise ValueError("Çifte şans yönü seçimle çelişiyor.")
    if rule.get("kind") == "btts":
        for label in facts:
            if not label.startswith("Son maçlarda ") or " maçlarında " not in label:
                continue
            owner = label.removeprefix("Son maçlarda ").split(" maçlarında ")[0]
            clubs = candidate.get("match", "").split(" – ")
            mentioned = {club for club in clubs if club and re.search(
                rf"(?<!\w){re.escape(club)}(?!\w)", reason, re.I
            )}
            if mentioned != {owner} or re.search(r"\b(?:aralarında|birbirlerine|bu serinin parçası\w*)\b", text):
                raise ValueError("Karşılıklı gol serisi yalnızca verinin sahibi olan takımla anlatılmalı.")
            if rule.get("outcome") == "yes" and not re.search(
                r"\b(?:karşılıklı gol|iki (?:takım|ekip|taraf) da gol|iki (?:takımın|ekibin|tarafın) da gol)", text
            ):
                raise ValueError("Seride iki tarafın da gol attığı açıklanmalı.")
        opposite = "yok" if rule["outcome"] == "yes" else "var"
        if re.search(rf"\b(?:kg|karşılıklı gol)\W+{opposite}\b", text):
            raise ValueError("Gerekçenin karşılıklı gol yönü seçimle çelişiyor.")
        if rule["outcome"] == "yes" and evidence_angle(facts) in {"scoring", "joint_scoring"}:
            if not re.search(r"\b(?:karşılıklı gol|iki (?:takım|ekip|taraf)(?:ın|in)? da gol)", text):
                raise ValueError("Gol yüzdelerinin karşılıklı golle ilişkisi belirtilmeli.")
            if _BOTH_SCORE in facts:
                clubs = candidate.get("match", "").split(" – ")
                if any(club and not re.search(rf"(?<!\w){re.escape(club)}(?!\w)", reason, re.I) for club in clubs):
                    raise ValueError("Karşılıklı gol için iki takımın da adı gerekli.")
            else:
                _check_team_percentages(reason, {
                    k.removesuffix(" gol atma olasılığı"): v for k, v in facts.items() if k.endswith(" gol atma olasılığı")
                })
    return reason
