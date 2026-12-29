import json

import pytest

from app import ai_match_analysis as ai
from app.commentary_language import turkish_commentary
from config.nvidia import nvidia_provider


CONTEXT = {
    "match_id": 3416410,
    "match": {"home": "Ipswich", "away": "Chelsea", "competition": "Premier League"},
    "model": {"candidate_markets": {"Maç sonucu 2 · Chelsea": 0.443},
              "method": "Independent Poisson model"},
}
SUMMARY = "## Özet\nPremier League maçında Chelsea galibiyeti %44,3 ile öne çıkıyor."
REASON = "Chelsea'nin deplasmandaki gol beklentisi daha yüksek."


def response(analysis=SUMMARY, reason=REASON):
    return json.dumps({"matches": [{
        "match_id": CONTEXT["match_id"], "analysis": analysis,
        "risk_selections": {"low": [], "medium": [
            {"market": "Maç sonucu 2 · Chelsea", "reason": reason},
        ]},
    }]})


def test_turkish_accepts_team_names_and_technical_abbreviations():
    assert turkish_commentary("Heart of Midlothian için beklenen gol (xG) 1,5.", {})
    assert turkish_commentary(SUMMARY, {"low": [{"reason": "Ev sahibi daha etkili."}]})


def test_result_code_is_not_a_winning_margin():
    pick = {"market": "Maç sonucu 2 · Chelsea", "reason": "Chelsea'nin 2 gol farkla kazanma ihtimali %44,3."}
    assert not turkish_commentary(SUMMARY, {"medium": [pick]})
    pick["reason"] = "Chelsea'nin deplasmanda kazanma ihtimali %44,3."
    assert turkish_commentary(SUMMARY, {"medium": [pick]})


@pytest.mark.parametrize("text", [
    "Ipswich Town host Chelsea in a Premier League fixture.",
    "## Özet\nIpswich Town host Chelsea in a Premier League fixture.",
    "Fenerbahçe are favourites.",
    "## Özet\nChelsea have been strong in their last five fixtures.",
    "Form iyi. Model predicts a draw.",
    "Modelin away_win olasılığı %44.",
    "Modelin expected goals toplamı 3,22.",
    "BTTS ihtimali yüksek.",
])
def test_language_check_rejects_mixed_text_in_either_field(text):
    assert not turkish_commentary(text, {})
    assert not turkish_commentary(SUMMARY, {"medium": [{"reason": text}]})


@pytest.mark.parametrize("first", [
    response(analysis="Ipswich host Chelsea in the Premier League."),
    response(reason="Model predicts away win with 44.3% probability."),
    response(),
])
def test_nvidia_validates_before_accepting_a_package(monkeypatch, first):
    calls = []

    def generate(context, **kwargs):
        calls.append(dict(context))
        assert "Türkçe" in kwargs["instructions_override"]
        if len(calls) == 1:
            assert "Türkçe" in context["yazım_kuralı"]
            assert "method" not in context["matches"][0]["model"]
            assert context["matches"][0]["match"]["ev sahibi"] == "Ipswich"
            assert context["matches"][0]["model"]["candidate_markets"] == CONTEXT["model"]["candidate_markets"]
        else:
            assert context["yeniden_yaz"] == json.loads(first)
        return first if len(calls) == 1 else response()

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_match_ai_packages([CONTEXT], fallback_providers=[nvidia_provider("test")])
    assert result[3416410]["analysis"] == SUMMARY
    assert result[3416410]["risk_selections"]["medium"][0]["reason"] == REASON
    assert len(calls) == (1 if first == response() else 2)
    assert "yeniden_yaz" not in calls[0]
    if len(calls) == 2:
        assert "yeniden_yaz" in calls[1]


def test_repeated_english_never_saved_or_disables_provider(monkeypatch):
    provider = nvidia_provider("test")
    calls = []

    def generate(context, **kwargs):
        calls.append(kwargs["model"])
        return response(reason="Both teams are strong.")

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    with pytest.raises(ai.MatchAnalysisAIError, match="Türkçe"):
        ai.generate_match_ai_packages([CONTEXT], fallback_providers=[provider])
    assert len(calls) == 2
    assert not provider.get("_disabled")
