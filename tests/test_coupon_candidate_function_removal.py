from app import main


def test_unused_coupon_market_candidates_helper_is_removed() -> None:
    assert not hasattr(main, "coupon_market_candidates")
