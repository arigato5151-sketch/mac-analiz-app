import json

import pytest

from app import ai_match_analysis as ai
from app.components.data import AI_COUPON_ALLOWED_MODELS
from config.nvidia import NVIDIA_API_URL, NVIDIA_MODEL, nvidia_provider


def test_nvidia_model_matches_coupon_migration(monkeypatch):
    monkeypatch.setenv("NVIDIA_MODEL", "custom-analysis-model")
    assert nvidia_provider("test")["model"] == "custom-analysis-model"
    provider = nvidia_provider("test", coupons=True)
    label = f"{provider['name']}: {provider['model']}"
    assert label in AI_COUPON_ALLOWED_MODELS


def test_nvidia_fallback_after_google_failure(monkeypatch):
    calls = []

    def respond(url, **kwargs):
        calls.append(url)
        if "googleapis.com" in url:
            return type("Failed", (), {"status_code": 401, "ok": False, "json": lambda self: {}})()
        assert url == NVIDIA_API_URL + "/chat/completions"
        body = kwargs["json"]
        assert body["model"] == NVIDIA_MODEL
        assert body["response_format"] == {"type": "json_object"}
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        coupons = _response()["coupons"]
        message = {"content": json.dumps({"coupons": coupons})}
        payload = {"choices": [{"message": message, "finish_reason": "stop"}]}
        return type("Success", (), {"status_code": 200, "ok": True, "json": lambda self: payload})()

    monkeypatch.setattr(ai.requests, "post", respond)
    nim = nvidia_provider("test", coupons=True)
    assert ai.check_nvidia_coupons(nim) == 4
    assert len(calls) == 1
    original = ai.generate_ai_coupon_variants

    def with_google(context, **kwargs):
        kwargs["api_key"] = "test"
        result = original(context, **kwargs)
        assert all(c["ai_model"] == f"NVIDIA NIM: {NVIDIA_MODEL}" for c in result)
        return result

    monkeypatch.setattr(ai, "generate_ai_coupon_variants", with_google)
    assert ai.check_nvidia_coupons(nim) == 4
    assert len(calls) == 3


def test_nvidia_error_hides_account_details(monkeypatch):
    class Missing:
        ok = False
        status_code = 404
        text = "Not found for account private-id"

    monkeypatch.setattr(ai.requests, "post", lambda *a, **kw: Missing())
    with pytest.raises(ai.MatchAnalysisAIError, match="HTTP 404") as error:
        ai.check_nvidia_coupons(nvidia_provider("test", coupons=True))
    assert "private-id" not in str(error.value)


def _reason(ref):
    team = {"C1": "Swansea", "C2": "Cardiff", "C3": "Norwich", "C4": "Stoke", "C5": "Brentford"}.get(ref, "Bilinmeyen")
    return f"{team} için 1,10 gol beklentisi takımın gol atma ihtimalini destekliyor."


def _response(balanced=("C2", "C4"), mixed=("C1", "C3")):
    return {"coupons": [
        {"variant": variant, "picks": [
            {"candidate_id": ref, "reason": _reason(ref)} for ref in refs
        ]}
        for variant, refs in (("balanced", balanced), ("mixed", mixed))
    ]}


@pytest.mark.parametrize("bad", [
    "invalid-json",
    '{"coupons":[]}',
    json.dumps(_response(balanced=("C1",))),
    json.dumps(_response()).replace('"reason"', '"evidence_id"'),
    json.dumps(_response(), ensure_ascii=False).replace(_reason("C1"), "İngilizce: The match is likely to be won."),
    json.dumps(_response(mixed=("C2", "C3", "C4"))),
    json.dumps(_response(balanced=("C1", "C3"), mixed=("C2", "C4"))),  # Inverted pair.
    json.dumps(_response(balanced=("C2", "C1"))),  # Same fixture within balanced.
    json.dumps(_response(mixed=("C1", "C4"))),  # Repeated across coupons.
    json.dumps(_response(mixed=("C1", "C999"))),
    json.dumps(_response(), ensure_ascii=False).replace(_reason("C2"), " "),
    json.dumps(_response(), ensure_ascii=False).replace(_reason("C1"), _reason("C3")),
])
def test_incomplete_nvidia_pair_never_enters_automatic_pool(monkeypatch, bad):
    prompts = []

    def incomplete(context, **kwargs):
        prompts.append(context)
        return bad

    monkeypatch.setattr(ai, "generate_match_analysis", incomplete)
    with pytest.raises(ai.MatchAnalysisAIError, match="Otomatik tamamlama yapılmadı"):
        ai.check_nvidia_coupons(nvidia_provider("test", coupons=True))
    assert len(prompts) == 1
    assert "correction" not in prompts[0] and prompts[0]["valid_pairs"]
    assert prompts[0]["requested_legs"] == 2


def _quality_context(probabilities):
    return {"requested_legs": 2, "minimum_odds": 1.40, "matches": [
        {"match_id": i, "match": f"Maç {i}", "commentary": "Eski yorum", "markets": [{
            "candidate_id": str(i), "market": "Wrexham 1,5 gol alt" if i == 1 else "1X",
            "probability": p, "iddaa_odds": 1.65, "profiles": ["medium", "low"],
            "evidence": {"ev sahibinin beklenen golü": "1,10"},
        }]} for i, p in enumerate(probabilities, 1)
    ]}


@pytest.mark.parametrize("primary", ["", "google"])
def test_nvidia_excludes_marginal_picks_on_first_response_and_fallback(monkeypatch, primary):
    context = _quality_context([0.503, 0.60, 0.74, 0.68, 0.66, 0.59999])
    prompts = []

    def generate(prompt, **kwargs):
        if kwargs["api_key"] == "google":
            raise ai.MatchAnalysisAIError("offline")
        prompts.append(prompt)
        assert [m["maç"] for m in prompt["maçlar"]] == ["Maç 2", "Maç 3", "Maç 4", "Maç 5"]
        assert "correction" not in prompt
        assert "Eski yorum" not in str(prompt)
        assert "Türkçe" in prompt["yazım_kuralı"]
        for match in prompt["maçlar"]:
            for opt in match["seçenekler"]:
                assert opt["veriler"] == {"ev sahibinin beklenen golü": "1,10"}
                assert "evidence" not in opt and "reason" not in opt
        assert "evidence_id" not in kwargs["instructions_override"]
        assert {"balanced": ["C3", "C5"], "mixed": ["C2", "C4"]} in prompt["valid_pairs"]
        return json.dumps(_response(balanced=("C5", "C3"), mixed=("C2", "C4")))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_ai_coupon_variants(
        context, api_key=primary, fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(prompts) == 1
    assert [p["probability"] for c in result for p in c["picks"]] == [0.66, 0.74, 0.60, 0.68]


def test_nvidia_never_lowers_floor_to_fill_missing_slot(monkeypatch):
    monkeypatch.setattr(ai, "generate_match_analysis", lambda *a, **kw: pytest.fail("no eligible pair"))
    with pytest.raises(ai.MatchAnalysisAIError, match="%60.*Otomatik tamamlama yapılmadı"):
        ai.generate_ai_coupon_variants(
            _quality_context([0.503, 0.60, 0.64, 0.79]), api_key="",
            fallback_providers=[nvidia_provider("test", coupons=True)],
        )


@pytest.mark.parametrize("probabilities", [
    [0.652097, 0.6616696, 0.7442107, 0.7251815],  # Saved pair 79/80.
    [0.60, 0.90, 0.74, 0.74],  # Higher mean, lower product.
    [0.61, 0.61, 0.61001, 0.61],  # Same rounded product on the cards.
])
def test_nvidia_excludes_inverted_pair_from_first_prompt(monkeypatch, probabilities):
    context = _quality_context(probabilities)
    prompts = []

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        assert "correction" not in prompt
        assert {"balanced": ["C1", "C2"], "mixed": ["C3", "C4"]} not in prompt["valid_pairs"]
        assert {"balanced": ["C3", "C4"], "mixed": ["C1", "C2"]} in prompt["valid_pairs"]
        return json.dumps(_response(("C3", "C4"), ("C1", "C2")))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_ai_coupon_variants(
        context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(prompts) == 1
    assert [[p["match_id"] for p in c["picks"]] for c in result] == [[3, 4], [1, 2]]
    assert all(p["ai_reason"] == _reason(f"C{p['match_id']}") for c in result for p in c["picks"])


def test_equal_probability_and_only_low_profile_markets_are_allowed(monkeypatch):
    context = _quality_context([0.80] * 4)
    for match in context["matches"]:
        match["markets"][0]["profiles"] = ["low"]

    def generate(prompt, **kwargs):
        assert "correction" not in prompt
        return json.dumps(_response())

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    balanced, mixed = ai.generate_ai_coupon_variants(
        context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert [p["match_id"] for p in balanced["picks"]] == [2, 4]
    assert [p["match_id"] for p in mixed["picks"]] == [1, 3]


def test_nvidia_first_prompt_checks_odds_without_inverting_probability(monkeypatch):
    # Reproduce coupons 81/82. Swapping entire groups would invert probability.
    context = _quality_context([0.6803, 0.6643, 0.6364, 0.615])
    for match, price in zip(context["matches"], [1.57, 1.65, 1.49, 1.51]):
        match["markets"][0]["iddaa_odds"] = price
    prompts = []

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        assert "correction" not in prompt
        assert "değerlerini çarp" not in kwargs["instructions_override"]
        assert {"balanced": ["C1", "C3"], "mixed": ["C2", "C4"]} in prompt["valid_pairs"]
        assert {"balanced": ["C1", "C2"], "mixed": ["C3", "C4"]} not in prompt["valid_pairs"]
        return json.dumps(_response(("C1", "C3"), ("C2", "C4")))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_ai_coupon_variants(
        context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(prompts) == 1
    assert [[p["match_id"] for p in c["picks"]] for c in result] == [[1, 3], [2, 4]]
    assert all(p["ai_reason"] == _reason(f"C{p['match_id']}") for c in result for p in c["picks"])


def test_nvidia_rejects_excessive_odds_even_if_display_totals_round_equal(monkeypatch):
    context = _quality_context([0.68, 0.67, 0.63, 0.62])
    for match, price in zip(context["matches"], [1.50, 1.50, 1.49, 1.51]):
        match["markets"][0]["iddaa_odds"] = price
    monkeypatch.setattr(ai, "generate_match_analysis",
                        lambda *a, **kw: json.dumps(_response(("C1", "C2"), ("C3", "C4"))))
    with pytest.raises(ai.MatchAnalysisAIError, match="toplam oranı.*Otomatik tamamlama yapılmadı"):
        ai.generate_ai_coupon_variants(
            context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
        )


def test_first_prompt_choices_do_not_fill_missing_model_picks(monkeypatch):
    prompts = []

    def incomplete(prompt, **kwargs):
        prompts.append(prompt)
        return json.dumps(_response(mixed=("C1",)))

    monkeypatch.setattr(ai, "generate_match_analysis", incomplete)
    with pytest.raises(ai.MatchAnalysisAIError, match="Otomatik tamamlama yapılmadı"):
        ai.generate_ai_coupon_variants(
            _quality_context([0.71, 0.61, 0.70, 0.68, 0.74]), api_key="",
            fallback_providers=[nvidia_provider("test", coupons=True)],
        )
    assert len(prompts) == 1 and len(prompts[0]["valid_pairs"]) > 1


@pytest.mark.parametrize("legs,fixtures", [(2, 50), (10, 10), (10, 13), (10, 40)])
def test_large_pool_keeps_reproducible_first_prompt_options(legs, fixtures):
    allowed = {
        f"C{i}": {"match_id": i // 2, "probability": 0.65, "market": str(i), "iddaa_odds": 1.57}
        for i in range(2 * fixtures)
    }
    pairs = ai._nvidia_pairs(allowed, legs)
    assert pairs and pairs == ai._nvidia_pairs(allowed, legs)
    for pair in pairs:
        assert len(set(pair["balanced"] + pair["mixed"])) == 2 * legs
        for refs in pair.values():
            assert len({allowed[k]["match_id"] for k in refs}) == legs


def test_no_compatible_pair_does_not_send_a_request(monkeypatch):
    context = _quality_context([0.75, 0.69, 0.64, 0.61])
    for match in context["matches"]:
        match["markets"][0]["iddaa_odds"] = 3 * match["markets"][0]["probability"]
    monkeypatch.setattr(ai, "generate_match_analysis", lambda *a, **kw: pytest.fail("No valid options"))
    with pytest.raises(ai.MatchAnalysisAIError, match="çifti bulunamadı"):
        ai.generate_ai_coupon_variants(
            context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
        )
