from app.main import _rank_coupon_candidates


def test_medium_profile_prefers_market_probability_nearest_to_target() -> None:
    candidates = [
        {"market": "far", "probability": 0.31},
        {"market": "near", "probability": 0.54},
        {"market": "also near", "probability": 0.56},
    ]

    ranked = _rank_coupon_candidates(candidates, "medium")

    assert ranked[0]["market"] == "near"


def test_low_profile_keeps_highest_probability_first() -> None:
    candidates = [
        {"market": "lower", "probability": 0.60},
        {"market": "higher", "probability": 0.82},
    ]

    ranked = _rank_coupon_candidates(candidates, "low")

    assert ranked[0]["market"] == "higher"
