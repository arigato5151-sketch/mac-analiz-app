import json

import pytest

from app import ai_match_analysis
from app.ai_match_analysis import MatchAnalysisAIError, generate_ai_coupon_variants


def candidate(candidate_id: str, match_id: int, probability: float, profile: str) -> dict:
    return {
        "candidate_id": candidate_id,
        "market": f"Market {candidate_id}",
        "market_family": "total_goals",
        "probability": probability,
        "reason": "Önceden kaydedilmiş maç seçimi.",
        "settlement": {"kind": "total_goals", "line": 2.5, "outcome": "üst"},
        "profiles": [profile],
    }


def test_generate_ai_coupon_variants_uses_only_allowed_cached_candidates(monkeypatch) -> None:
    payload = {
        "coupons": [
            {
                "variant": "balanced",
                "picks": [
                    {"candidate_id": "C2", "reason": "Dengeli senaryo."},
                    {"candidate_id": "C4", "reason": "Model bandında."},
                ],
            },
            {
                "variant": "mixed",
                "picks": [
                    {"candidate_id": "C1", "reason": "Temkinli seçim."},
                    {"candidate_id": "C4", "reason": "Farklı market."},
                ],
            },
        ]
    }
    seen_context = {}

    def fake_generate(context, **kwargs):
        seen_context.update(context)
        return json.dumps(payload)

    monkeypatch.setattr(ai_match_analysis, "generate_match_analysis", fake_generate)
    matches = [
        {
            "match_id": 1,
            "match": "A – B",
            "commentary": "Mevcut yorum",
            "markets": [
                candidate("low-1", 1, 0.71, "low"),
                candidate("medium-1", 1, 0.61, "medium"),
            ],
        },
        {
            "match_id": 2,
            "match": "C – D",
            "commentary": "Başka mevcut yorum",
            "markets": [
                candidate("low-2", 2, 0.64, "low"),
                candidate("medium-2", 2, 0.58, "medium"),
            ],
        },
    ]

    result = generate_ai_coupon_variants(
        {"matches": matches, "requested_legs": 2, "coupon_date": "2026-12-01"},
        api_key="server-only",
    )

    options = seen_context["matches"][0]["available_ai_and_model_selections"]
    assert [(opt["candidate_id"], opt["eligible_variants"]) for opt in options] == [
        ("C1", ["balanced", "mixed"]), ("C2", ["balanced", "mixed"])
    ]
    assert result[0]["variant"] == "balanced"
    assert result[0]["picks"][0]["candidate_id"] == "low-1"
    assert result[0]["picks"][0]["ai_reason"] == "Temkinli seçim."
    assert result[0]["picks"][1]["candidate_id"] == "low-2"
    assert result[0]["picks"][1]["ai_reason"].startswith(ai_match_analysis.AUTO_COMPLETION_REASON)
    assert result[1]["picks"][0]["candidate_id"] == "medium-1"
    assert result[1]["picks"][0]["ai_reason"] == "Dengeli senaryo."
    assert len(result) == 2
    assert {item["variant"] for item in result} == {"balanced", "mixed"}
    assert [len(item["picks"]) for item in result] == [2, 2]
    assert all(pick["status"] == "pending" for item in result for pick in item["picks"])
    assert seen_context["matches"][0]["existing_commentary"] == "Mevcut yorum"
    assert "Maç özeti" not in seen_context["matches"][0]["existing_commentary"]


def test_generate_ai_coupon_variants_rejects_unsupported_or_duplicate_picks(monkeypatch) -> None:
    first = candidate("allowed-1", 1, 0.65, "low")
    first["profiles"] = ["low", "medium"]
    second = candidate("allowed-2", 2, 0.62, "low")
    second["profiles"] = ["low", "medium"]
    matches = [
        {"match_id": 1, "markets": [first]},
        {"match_id": 2, "markets": [second]},
    ]
    payload = {
        "coupons": [
            {
                "variant": name,
                "picks": [
                    {"candidate_id": "C1", "reason": "A"},
                    {"candidate_id": "C2", "reason": "B"},
                ],
            }
            for name in ("balanced", "mixed")
        ]
    }
    monkeypatch.setattr(
        ai_match_analysis,
        "generate_match_analysis",
        lambda *_args, **_kwargs: json.dumps(payload),
    )

    with pytest.raises(MatchAnalysisAIError, match="geçersiz veya birbirini tekrar"):
        generate_ai_coupon_variants(
            {"matches": matches, "requested_legs": 2},
            api_key="server-only",
        )


def test_fallback_preserves_mixed_picks_and_database_ids(monkeypatch):
    matches = [
        {"match_id": mid, "markets": [
            candidate(f"{mid}:abc", mid, 0.55, "medium"),
            candidate(f"{mid}:def", mid, 0.61, "medium"),
            candidate(f"{mid}:xyz", mid, 0.45, "medium"),
        ]}
        for mid in (1, 2)
    ]

    def generate(context, **kwargs):
        picks = []
        for match in context["matches"]:
            options = match["available_ai_and_model_selections"]
            assert len(options) == 2
            picks.append({"candidate_id": options[0]["candidate_id"], "reason": "Model olasılığı %54."})
        return json.dumps({"coupons": [{"variant": "mixed", "picks": picks}]})

    monkeypatch.setattr(ai_match_analysis, "generate_match_analysis", generate)
    balanced, mixed = generate_ai_coupon_variants({"matches": matches}, api_key="test")
    assert [p["candidate_id"] for p in mixed["picks"]] == ["1:abc", "2:abc"]
    assert all(p["ai_reason"] == "Model olasılığı %55.0." for p in mixed["picks"])
    assert [p["candidate_id"] for p in balanced["picks"]] == ["1:def", "2:def"]
    assert all("otomatik" in p["ai_reason"] for p in balanced["picks"])


def test_stored_reason_uses_card_rounding_without_changing_other_statistics():
    text = "İç sahada %70 başarı ve %64.1 model olasılığına sahip tercih."
    assert ai_match_analysis.coupon_reason(text, 0.6418657) == text.replace("64.1", "64.2")


def test_reordering_cannot_promote_a_mixed_only_market(monkeypatch):
    matches = [
        {"match_id": mid, "markets": [candidate(str(mid), mid, p, "medium")]}
        for mid, p in enumerate([0.56, 0.56, 0.54, 0.70], 1)
    ]
    payload = {"coupons": [
        {"variant": variant, "picks": [{"candidate_id": ref, "reason": "test"} for ref in refs]}
        for variant, refs in [("balanced", ["C1", "C2"]), ("mixed", ["C3", "C4"])]
    ]}
    monkeypatch.setattr(ai_match_analysis, "generate_match_analysis", lambda *a, **kw: json.dumps(payload))
    with pytest.raises(MatchAnalysisAIError, match="Dengeli seçim sınırını"):
        generate_ai_coupon_variants({"matches": matches}, api_key="test")


def test_price_floor_applies_before_prompt_and_during_automatic_completion(monkeypatch):
    matches = []
    for mid in (1, 2):
        options = [
            candidate(f"{mid}-{idx}", mid, 0.55 + idx / 100, "medium") | {"iddaa_odds": price}
            for idx, price in enumerate([None, 1.14, 1.21, float("nan"), 1.40, 1.63])
        ]
        matches.append({"match_id": mid, "markets": options})

    def generate(context, **kwargs):
        for match in context["matches"]:
            options = match["available_ai_and_model_selections"]
            assert [item["iddaa_odds"] for item in options] == [1.40, 1.63]
        return json.dumps({"coupons": [{"variant": "mixed", "picks": [
            {"candidate_id": "C1", "reason": "Yorumla uyumlu."}
        ]}]})

    monkeypatch.setattr(ai_match_analysis, "generate_match_analysis", generate)
    result = generate_ai_coupon_variants({"matches": matches, "minimum_odds": 1.40}, api_key="test")
    picks = [p for coupon in result for p in coupon["picks"]]
    assert {p["candidate_id"] for p in picks} == {"1-4", "1-5", "2-4", "2-5"}
    assert sum("otomatik" in p["ai_reason"] for p in picks) == 3
    assert result[1]["picks"][0]["ai_reason"] == "Yorumla uyumlu."
    assert not ai_match_analysis._coupon_order_error(*result)
