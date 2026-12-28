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
            for variant, refs in (("balanced", ["C1", "C3"]), ("mixed", ["C2", "C4"]))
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


def _response(balanced=("C1", "C3"), mixed=("C2", "C4")):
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
    json.dumps(_response(balanced=("C2", "C3"))),  # C2 is mixed-only.
    json.dumps(_response(mixed=("C2", "C1"))),  # Same fixture within mixed.
    json.dumps(_response(mixed=("C1", "C4"))),  # Repeated across coupons.
    json.dumps(_response(mixed=("C2", "C999"))),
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
    assert prompts[0]["eligible_ids"]["balanced"] == ["C1", "C3"]
    assert prompts[0]["required_picks_per_coupon"] == 2


def test_nvidia_retry_uses_only_complete_second_response(monkeypatch):
    replies = iter([_response(mixed=("C2",)), _response()])

    def generate(context, **kwargs):
        return json.dumps(next(replies))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    assert ai.check_nvidia_coupons(nvidia_provider("test", coupons=True)) == 4
