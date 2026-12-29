"""Language checks for the visible parts of match commentary, not market IDs."""

import re
from typing import Any


# Team and competition names (e.g. Sheffield United, Premier League) are often
# English. Check football prose and leaked input fields instead of proper names.
_ENGLISH_TERMS = re.compile(
    r"\b(?:home|away|goals?|matches|wins?|draws?|scores?|scoring|scored|concedes?|"
    r"conceded|expected|probabilit(?:y|ies)|likely|predicts?|odds|both teams|"
    r"clean sheets?|per (?:game|match)|over|under|btts|no[- ]vig|"
    r"[a-z]+_[a-z0-9_]+)\b",
    re.IGNORECASE,
)
_ENGLISH_WORDS = re.compile(
    r"\b(?:the|is|are|will|with|their|has|have|from|for|and|than|this|in|to|of|"
    r"against|should|can|but|while|more|less|both|teams?)\b", re.IGNORECASE,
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
        if not isinstance(items, list) or any(
            not isinstance(item, dict) or not _turkish_text(item.get("reason"))
            for item in items
        ):
            return False
    return True
