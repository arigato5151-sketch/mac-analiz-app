"""Environment-backed application settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPCOMING_HORIZON_DAYS = 1
PRE_MATCH_DECISION_LEAD_MINUTES = 20


class ConfigurationError(RuntimeError):
    """Raised when a required environment setting is missing."""


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _load_streamlit_secrets() -> None:
    """Expose Streamlit Cloud secrets through the same settings interface.

    Importing Streamlit is intentionally best-effort: CLI jobs and tests do not
    need the Streamlit runtime, while the web app can keep its credentials in
    ``st.secrets`` instead of a checked-in ``.env`` file.
    """
    try:
        import streamlit as st

        for key in (
            "SUPABASE_URL",
            "SUPABASE_ANON_KEY",
            "GOOGLE_API_KEY",
            "GOOGLE_MODEL",
            "GEMINI_API_KEY",
            "GEMINI_MODEL",
            "GROQ_API_KEY",
            "GROQ_MODEL",
            "NVIDIA_API_KEY",
            "NVIDIA_MODEL",
        ):
            if not os.getenv(key):
                value = st.secrets.get(key)
                if value:
                    os.environ[key] = str(value).strip()
    except Exception:
        # Settings must remain usable outside Streamlit and before secrets are
        # configured; the caller will report the precise missing keys.
        return


def get_optional_setting(name: str, default: str = "") -> str:
    """Read an optional setting from the local environment or Streamlit secrets."""
    _load_env_file(PROJECT_ROOT / ".env")
    _load_streamlit_secrets()
    aliases = {
        "GOOGLE_API_KEY": "GEMINI_API_KEY",
        "GOOGLE_MODEL": "GEMINI_MODEL",
    }
    return os.getenv(name, os.getenv(aliases.get(name, ""), default)).strip()


@dataclass(frozen=True, slots=True)
class Settings:
    api_football_key: str
    supabase_url: str
    supabase_service_role_key: str
    request_timeout_seconds: float = 30.0


@dataclass(frozen=True, slots=True)
class PublicSupabaseSettings:
    """Read-only settings safe to provide to the Streamlit frontend."""

    supabase_url: str
    supabase_anon_key: str
    request_timeout_seconds: float = 30.0


@dataclass(frozen=True, slots=True)
class SupabaseAdminSettings:
    """Credentials required for database administration commands."""

    supabase_url: str
    supabase_service_role_key: str
    request_timeout_seconds: float = 30.0


def get_settings(env_file: Path | None = None) -> Settings:
    _load_env_file(env_file or PROJECT_ROOT / ".env")
    _load_streamlit_secrets()

    values = {
        "API_FOOTBALL_KEY": os.getenv("API_FOOTBALL_KEY", "").strip(),
        "SUPABASE_URL": os.getenv("SUPABASE_URL", "").strip().rstrip("/"),
        "SUPABASE_SERVICE_ROLE_KEY": os.getenv(
            "SUPABASE_SERVICE_ROLE_KEY", ""
        ).strip(),
    }
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ConfigurationError(
            f"Missing required environment settings: {', '.join(missing)}"
        )

    return Settings(
        api_football_key=values["API_FOOTBALL_KEY"],
        supabase_url=values["SUPABASE_URL"],
        supabase_service_role_key=values["SUPABASE_SERVICE_ROLE_KEY"],
    )


def get_supabase_admin_settings(
    env_file: Path | None = None,
) -> SupabaseAdminSettings:
    """Load only the credentials required for Supabase administration."""
    _load_env_file(env_file or PROJECT_ROOT / ".env")
    _load_streamlit_secrets()
    values = {
        "SUPABASE_URL": os.getenv("SUPABASE_URL", "").strip().rstrip("/"),
        "SUPABASE_SERVICE_ROLE_KEY": os.getenv(
            "SUPABASE_SERVICE_ROLE_KEY", ""
        ).strip(),
    }
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ConfigurationError(
            f"Missing Supabase administration settings: {', '.join(missing)}"
        )
    return SupabaseAdminSettings(
        supabase_url=values["SUPABASE_URL"],
        supabase_service_role_key=values["SUPABASE_SERVICE_ROLE_KEY"],
    )


def get_public_supabase_settings(
    env_file: Path | None = None,
) -> PublicSupabaseSettings:
    """Load the least-privileged credentials used by the UI only."""
    _load_env_file(env_file or PROJECT_ROOT / ".env")
    _load_streamlit_secrets()
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    anon_key = os.getenv("SUPABASE_ANON_KEY", "").strip()
    missing = [
        name
        for name, value in {
            "SUPABASE_URL": url,
            "SUPABASE_ANON_KEY": anon_key,
        }.items()
        if not value
    ]
    if missing:
        raise ConfigurationError(
            f"Missing public Supabase settings: {', '.join(missing)}"
        )
    return PublicSupabaseSettings(supabase_url=url, supabase_anon_key=anon_key)
