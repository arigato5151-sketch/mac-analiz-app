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
        coupons = [
            {"variant": variant, "picks": [
                {"candidate_id": ref, "evidence_id": ref + "M"} for ref in refs
            ]}
            for variant, refs in (("balanced", ["C2", "C4"]), ("mixed", ["C1", "C3"]))
        ]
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


def _response(balanced=("C2", "C4"), mixed=("C1", "C3")):
    return {"coupons": [
        {"variant": variant, "picks": [
            {"candidate_id": ref, "evidence_id": ref + "M"} for ref in refs
        ]}
        for variant, refs in (("balanced", balanced), ("mixed", mixed))
    ]}


@pytest.mark.parametrize("bad", [
    "invalid-json",
    '{"coupons":[]}',
    json.dumps(_response(balanced=("C1",))),
    json.dumps(_response()).replace('"evidence_id": "C1M"', '"reason": "BTTS"'),
    json.dumps(_response()).replace("C1M", "C1F"),
    json.dumps(_response(mixed=("C2", "C3", "C4"))),
    json.dumps(_response(balanced=("C1", "C3"), mixed=("C2", "C4"))),  # Inverted pair.
    json.dumps(_response(balanced=("C2", "C1"))),  # Same fixture within balanced.
    json.dumps(_response(mixed=("C1", "C4"))),  # Repeated across coupons.
    json.dumps(_response(mixed=("C1", "C999"))),
    json.dumps(_response(), ensure_ascii=False).replace("C2M", " "),
    json.dumps(_response(), ensure_ascii=False).replace("C1M", "C3M"),
])
def test_incomplete_nvidia_pair_never_enters_automatic_pool(monkeypatch, bad):
    prompts = []

    def incomplete(context, **kwargs):
        prompts.append(context)
        return bad

    monkeypatch.setattr(ai, "generate_match_analysis", incomplete)
    with pytest.raises(ai.MatchAnalysisAIError, match="Otomatik tamamlama yapılmadı"):
        ai.check_nvidia_coupons(nvidia_provider("test", coupons=True))
    assert len(prompts) == 2
    assert "correction" not in prompts[0] and prompts[1]["correction"]
    assert prompts[0]["eligible_ids"]["balanced"] == ["C2", "C4", "C1", "C3"]
    assert prompts[0]["required_picks_per_coupon"] == 2


def test_nvidia_retry_uses_only_complete_second_response(monkeypatch):
    replies = iter([_response(mixed=("C2",)), _response()])

    def generate(context, **kwargs):
        return json.dumps(next(replies))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    assert ai.check_nvidia_coupons(nvidia_provider("test", coupons=True)) == 4


def _quality_context(probabilities):
    return {"requested_legs": 2, "minimum_odds": 1.40, "matches": [
        {"match_id": i, "markets": [{
            "candidate_id": str(i), "market": "Wrexham 1,5 gol alt" if i == 1 else "1X",
            "probability": p, "iddaa_odds": 1.65, "profiles": ["medium", "low"],
            "evidence": {"M": "Doğrulanmış model verisi"},
        }]} for i, p in enumerate(probabilities, 1)
    ]}


@pytest.mark.parametrize("primary", ["", "google"])
def test_nvidia_excludes_marginal_picks_even_on_retry_and_fallback(monkeypatch, primary):
    context = _quality_context([0.503, 0.60, 0.74, 0.68, 0.66, 0.59999])
    prompts = []

    def generate(prompt, **kwargs):
        if kwargs["api_key"] == "google":
            raise ai.MatchAnalysisAIError("offline")
        prompts.append(prompt)
        assert [m["match_id"] for m in prompt["matches"]] == [2, 3, 4, 5]
        assert prompt["eligible_ids"]["mixed"] == ["C3", "C4", "C5", "C2"]
        assert "0.50" not in kwargs["instructions_override"]
        # Invent a filtered ID in the first reply. It must never reach storage.
        refs = ("C1", "C3") if len(prompts) == 1 else ("C5", "C3")
        return json.dumps(_response(balanced=refs, mixed=("C2", "C4")))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_ai_coupon_variants(
        context, api_key=primary, fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(prompts) == 2 and prompts[-1]["correction"]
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
def test_nvidia_retries_inverted_pair_using_unrounded_product(monkeypatch, probabilities):
    context = _quality_context(probabilities)
    prompts = []

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        assert set(prompt["eligible_ids"]["balanced"]) == {"C1", "C2", "C3", "C4"}
        if len(prompts) == 1:
            return json.dumps(_response(("C1", "C2"), ("C3", "C4")))
        assert "birleşik olasılığı" in prompt["correction"]
        assert "C1, C2" in prompt["correction"] and "C3, C4" in prompt["correction"]
        return json.dumps(_response(("C3", "C4"), ("C1", "C2")))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_ai_coupon_variants(
        context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(prompts) == 2
    assert [[p["match_id"] for p in c["picks"]] for c in result] == [[3, 4], [1, 2]]
    assert all(p["ai_reason"] == "Doğrulanmış model verisi" for c in result for p in c["picks"])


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


def test_nvidia_retry_corrects_odds_without_inverting_probability(monkeypatch):
    # Reproduce coupons 81/82. Swapping entire groups would invert probability.
    context = _quality_context([0.6803, 0.6643, 0.6364, 0.615])
    for match, price in zip(context["matches"], [1.57, 1.65, 1.49, 1.51]):
        match["markets"][0]["iddaa_odds"] = price
    prompts = []

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            return json.dumps(_response(("C1", "C2"), ("C3", "C4")))
        assert "2.5905" in prompt["correction"] and "2.2499" in prompt["correction"]
        assert {"balanced": ["C1", "C3"], "mixed": ["C2", "C4"]} in prompt["valid_pairs"]
        assert {"balanced": ["C1", "C2"], "mixed": ["C3", "C4"]} not in prompt["valid_pairs"]
        return json.dumps(_response(("C1", "C3"), ("C2", "C4")))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_ai_coupon_variants(
        context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(prompts) == 2
    assert [[p["match_id"] for p in c["picks"]] for c in result] == [[1, 3], [2, 4]]
    assert all(p["ai_reason"] == "Doğrulanmış model verisi" for c in result for p in c["picks"])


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


def test_retry_choices_do_not_fill_missing_model_picks(monkeypatch):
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
    assert "valid_pairs" not in prompts[0] and len(prompts[1]["valid_pairs"]) > 1
    assert ai._nvidia_retry_options({str(i): {} for i in range(100)}, 10) == []
