"""Language checks for the visible parts of match commentary, not market IDs."""

import re
from typing import Any


# Keep the JSON contract and actual market names intact. Localize the model
# labels most often copied verbatim into the narrative and selection reasons.
_LABELS = {
    "home": "ev sahibi", "away": "deplasman", "draw": "beraberlik",
    "home_win": "ev sahibi galibiyeti", "away_win": "deplasman galibiyeti",
    "expected_goals": "beklenen gol", "both_teams_to_score": "karşılıklı gol",
    "btts": "karşılıklı gol", "over_2_5": "2,5 gol üst",
    "most_likely_score": "en olası skor", "most_likely_result": "en olası sonuç",
    "probabilities": "olasılıklar", "score": "skor", "probability": "olasılık",
    "first_half": "ilk yarı", "second_half": "ikinci yarı",
    "home_recent_summary": "ev sahibinin son maçları",
    "away_recent_summary": "deplasman takımının son maçları",
    "home_venue_summary": "ev sahibinin iç saha maçları",
    "away_venue_summary": "konuk takımın dış saha maçları",
    "matches": "maç sayısı", "wins": "galibiyet", "draws": "beraberlik sayısı",
    "losses": "mağlubiyet", "points_per_match": "maç başına puan",
    "goals_for_per_match": "maç başına atılan gol",
    "goals_against_per_match": "maç başına yenilen gol",
    "odds": "oran", "iddaa_odds": "İddaa oranları",
    "no_vig_market_probability": "marjdan arındırılmış piyasa olasılığı",
    "raw_implied_probability": "marj dahil olasılık", "brier_score": "Brier puanı",
}


def turkish_input_labels(value: Any) -> Any:
    if isinstance(value, list):
        return [turkish_input_labels(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key == "most_likely_result" and isinstance(item, str):
            item = _LABELS.get(item, item)
        result[_LABELS.get(key, key)] = (
            item if key in ("candidate_markets", "expected_goals")
            else turkish_input_labels(item)
        )
    return result


# Team and competition names (e.g. Sheffield United, Premier League) are often
# English. Check football prose and leaked input fields instead of proper names.
_ENGLISH_TERMS = re.compile(
    r"\b(?:home|away|goals?|matches|wins?|draws?|scores?|scoring|scored|concedes?|"
    r"conceded|expected|probabilit(?:y|ies)|likely|predicts?|odds|both teams|"
    r"hosts?|fixtures?|favou?rites?|strong|defen[cs]e|attacking|chances?|"
    r"clean sheets?|per (?:game|match)|over|under|btts|no[- ]vig|overround|"
    r"medium|low|discrete|match|expectasyon\w*|"
    r"[a-z]+_[a-z0-9_]+)\b",
    re.IGNORECASE,
)
_ENGLISH_WORDS = re.compile(
    r"\b(?:the|is|are|will|with|their|has|have|from|for|and|than|this|in|to|of|"
    r"against|should|but|while|more|less|both|teams?|was|were|they|looks?)\b", re.IGNORECASE,
)
_TURKISH = re.compile(
    r"(?-i:[çğıöşüÇĞİÖŞÜ])|\b(?:ve|ile|ev|sahibi|gol|takim|deplasman\w*|beklenen|"
    r"galibiyet\w*|beraberlik\w*|orta|son|formu|daha|iki|bir|bu|puan\w*|"
    r"analiz|veri\w*|kaleyi|savunma\w*|modelin|etkili|olabilir|bekleniyor)\b",
    re.IGNORECASE,
)


def _turkish_text(text: Any) -> bool:
    if not isinstance(text, str) or not _TURKISH.search(text):
        return False
    if _ENGLISH_TERMS.search(text):
        return False
    # A Turkish title alone must not make an English paragraph acceptable.
    for sentence in re.split(r"[.!?\n]+", text):
        if len(_ENGLISH_WORDS.findall(sentence)) >= 2 and not _TURKISH.search(sentence):
            return False
    return True


def turkish_commentary(analysis: Any, selections: Any) -> bool:
    """Validate the narrative and every displayed selection reason separately."""
    if not _turkish_text(analysis) or not isinstance(selections, dict):
        return False
    for profile in ("low", "medium"):
        items = selections.get(profile, [])
        if not isinstance(items, list):
            return False
        for item in items:
            if not isinstance(item, dict) or not _turkish_text(item.get("reason")):
                return False
            # In 1X2 markets the selection code denotes a side, never a margin.
            if str(item.get("market", "")).startswith("Maç sonucu ") and re.search(
                r"\b(?:[12]|bir|iki)\s+gol\s+fark\w*\s+(?:kazan|galip|yenme)",
                item["reason"], re.IGNORECASE,
            ):
                return False
    return True
