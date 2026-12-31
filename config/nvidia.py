"""Shared NVIDIA NIM settings for coupon and match analysis requests."""

from typing import Any

from config.settings import get_optional_setting

NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
# The runs table records the selector. Prose is independently authored on NIM.
NVIDIA_REASON_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1"


def nvidia_provider(api_key: str, *, coupons: bool = False) -> dict[str, Any]:
    # Coupon writes must use the exact name permitted by the database.
    model = NVIDIA_MODEL if coupons else get_optional_setting("NVIDIA_MODEL") or NVIDIA_MODEL
    return {
        "provider": "openai_compatible",
        "name": "NVIDIA NIM",
        "api_key": api_key,
        "base_url": NVIDIA_API_URL,
        "model": model,
        "strict_json_schema": False,
        "max_output_tokens": 4096 if coupons else 2600,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "request_timeout_seconds": 90,
        "reason_timeout_seconds": 150,
    }
