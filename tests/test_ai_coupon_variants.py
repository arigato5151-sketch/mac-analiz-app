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
                "variant": "low_risk",
                "picks": [
                    {"candidate_id": "low-1", "reason": "Yorumla uyumlu."},
                    {"candidate_id": "low-2", "reason": "Model olasılığı yüksek."},
                ],
            },
            {
                "variant": "balanced",
                "picks": [
                    {"candidate_id": "medium-1", "reason": "Dengeli senaryo."},
                    {"candidate_id": "medium-2", "reason": "Model bandında."},
                ],
            },
            {
                "variant": "mixed",
                "picks": [
                    {"candidate_id": "low-1", "reason": "Temkinli seçim."},
                    {"candidate_id": "medium-2", "reason": "Farklı market."},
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
                candidate("medium-1", 1, 0.51, "medium"),
            ],
        },
        {
            "match_id": 2,
            "match": "C – D",
            "commentary": "Başka mevcut yorum",
            "markets": [
                candidate("low-2", 2, 0.64, "low"),
                candidate("medium-2", 2, 0.44, "medium"),
            ],
        },
    ]

    result = generate_ai_coupon_variants(
        {"matches": matches, "requested_legs": 2, "coupon_date": "2026-12-01"},
        api_key="server-only",
    )

    assert len(result) == 3
    assert {item["variant"] for item in result} == {"low_risk", "balanced", "mixed"}
    assert [len(item["picks"]) for item in result] == [2, 2, 2]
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
                    {"candidate_id": "allowed-1", "reason": "A"},
                    {"candidate_id": "allowed-2", "reason": "B"},
                ],
            }
            for name in ("low_risk", "balanced", "mixed")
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
