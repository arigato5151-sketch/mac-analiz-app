"""Supabase email/password authentication for the Streamlit UI."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import requests
import streamlit as st

from config.settings import get_public_supabase_settings

AUTH_SESSION_KEY = "_supabase_auth_session"
AUTH_REFRESH_COOKIE = "mac_analiz_auth_refresh"
AUTH_COOKIE_COMPONENT_KEY = "supabase_auth_cookie_manager"
AUTH_CLEAR_COOKIE_KEY = "_supabase_auth_clear_cookie"
AUTH_COOKIE_SYNCED = "_auth_cookie_synced"
AUTH_RESTORE_BLOCKED = "_auth_restore_blocked"
AUTH_RETRY_AT = "_auth_retry_at"
AUTH_SIDEBAR_ACTIVE = "_auth_sidebar_active"
AUTH_NOTICE_KEY = "_supabase_auth_notice"
PASSWORD_WIDGET_GENERATION_KEY = "_supabase_auth_password_generation"
AUTH_TIMEOUT_SECONDS = 10.0
AUTH_COOKIE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60


class AuthError(RuntimeError):
    """Safe, user-facing authentication error without provider response details."""


class AuthUnavailable(AuthError):
    """Temporary failure. Keep the current refresh credential for a later attempt."""


def _auth_request(
    method: str,
    endpoint: str,
    *,
    payload: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    access_token: str | None = None,
) -> dict[str, Any]:
    settings = get_public_supabase_settings()
    headers = {
        "apikey": settings.supabase_anon_key,
        "Content-Type": "application/json",
    }
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"

    try:
        response = requests.request(
            method,
            f"{settings.supabase_url}/auth/v1/{endpoint.lstrip('/')}",
            params=params,
            headers=headers,
            json=payload,
            timeout=AUTH_TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        raise AuthUnavailable("Supabase Auth servisine ulaşılamadı. Biraz sonra yeniden deneyin.") from None

    try:
        decoded = response.json()
    except ValueError:
        decoded = {}
    result = decoded if isinstance(decoded, dict) else {}

    if not response.ok:
        error_code = str(result.get("error_code") or result.get("code") or "")
        if response.status_code in {408, 429} or response.status_code >= 500:
            raise AuthUnavailable("Oturum servisi geçici olarak kullanılamıyor. Biraz sonra yeniden deneyin.")
        elif error_code in {"invalid_credentials", "invalid_grant"}:
            message = "E-posta veya parola geçersiz."
        elif error_code == "weak_password":
            message = "Bu parola Supabase parola kurallarını karşılamıyor."
        else:
            message = "Kimlik doğrulama tamamlanamadı. E-posta ve Auth ayarlarını kontrol edin."
        raise AuthError(message)

    return result


def _session_from_response(result: dict[str, Any], email: str) -> dict[str, Any] | None:
    access_token = result.get("access_token")
    refresh_token = result.get("refresh_token")
    if not access_token or not refresh_token:
        return None

    user = result.get("user") if isinstance(result.get("user"), dict) else {}
    expires_at = result.get("expires_at")
    if not isinstance(expires_at, (int, float)):
        expires_at = int(time.time()) + int(result.get("expires_in") or 3600)
    return {
        "access_token": str(access_token),
        "refresh_token": str(refresh_token),
        "expires_at": int(expires_at),
        "user_id": str(user.get("id") or ""),
        "email": str(user.get("email") or email),
    }


def sign_in(email: str, password: str) -> dict[str, Any]:
    result = _auth_request(
        "POST",
        "token",
        params={"grant_type": "password"},
        payload={"email": email.strip(), "password": password},
    )
    session = _session_from_response(result, email.strip())
    if session is None:
        raise AuthError("Giriş oturumu oluşturulamadı. E-posta doğrulamanız gerekebilir.")
    return session


def sign_up(email: str, password: str) -> dict[str, Any] | None:
    result = _auth_request(
        "POST",
        "signup",
        payload={"email": email.strip(), "password": password},
    )
    return _session_from_response(result, email.strip())


def _refresh(session: dict[str, Any]) -> dict[str, Any]:
    result = _auth_request(
        "POST",
        "token",
        params={"grant_type": "refresh_token"},
        payload={"refresh_token": str(session.get("refresh_token") or "")},
    )
    updated = _session_from_response(result, str(session.get("email") or ""))
    if updated is None:
        raise AuthUnavailable("Oturum servisi eksik yanıt verdi. Biraz sonra yeniden deneyin.")
    return updated


def _serialize_auth_cookie(session: dict[str, Any]) -> str:
    """Encode only the refresh credential needed to restore an auth session."""
    session_data = {"refresh_token": str(session.get("refresh_token") or "")}
    if session.get("user_id"):
        session_data["user_id"] = str(session["user_id"])
    payload = json.dumps(session_data, separators=(",", ":")).encode("utf-8")
    return "v2." + base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _session_from_auth_cookie(value: str) -> dict[str, Any] | None:
    """Decode current or legacy cookies without restoring access tokens from them."""
    if not value.startswith(("v1.", "v2.")):
        return {"refresh_token": value} if value else None
    try:
        encoded = value[3:]
        payload = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        data = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("refresh_token"), str) or not data["refresh_token"]:
        return None
    session = {"refresh_token": str(data["refresh_token"])}
    if data.get("user_id"):
        session["user_id"] = str(data["user_id"])
    return session


def _forget_session() -> None:
    st.session_state.pop(AUTH_SESSION_KEY, None)
    st.session_state.pop(AUTH_RETRY_AT, None)
    st.session_state.pop(AUTH_COOKIE_SYNCED, None)
    st.session_state[AUTH_CLEAR_COOKIE_KEY] = True
    # The initial request and the browser component can still contain the old
    # credential after deletion. Do not restore it on subsequent reruns.
    st.session_state[AUTH_RESTORE_BLOCKED] = True


def _store_session(session: dict[str, Any]) -> None:
    for key in (AUTH_RESTORE_BLOCKED, AUTH_CLEAR_COOKIE_KEY, AUTH_RETRY_AT, AUTH_COOKIE_SYNCED):
        st.session_state.pop(key, None)
    st.session_state[AUTH_SESSION_KEY] = session


def get_auth_session(*, refresh_token: str | None = None) -> dict[str, Any] | None:
    """Rotate only from the sidebar, which can persist the returned credential."""
    state = st.session_state
    if state.get(AUTH_CLEAR_COOKIE_KEY) or state.get(AUTH_RESTORE_BLOCKED):
        return None
    session = state.get(AUTH_SESSION_KEY)
    now = time.time()
    expires = int(session.get("expires_at") or 0) if isinstance(session, dict) else 0
    if expires > now + 60:
        return session

    # Data helpers run after the sidebar and must never rotate a second time
    # or fall back to the cookie from the initial WebSocket handshake.
    if refresh_token is None and state.get(AUTH_SIDEBAR_ACTIVE):
        return session if expires > now else None
    if state.get(AUTH_RETRY_AT, 0) > now:
        return session if expires > now else None

    if refresh_token is None:
        refresh_token = st.context.cookies.get(AUTH_REFRESH_COOKIE)
    if refresh_token:
        source = _session_from_auth_cookie(str(refresh_token))
        if source is None:
            _forget_session()
            state[AUTH_NOTICE_KEY] = (
                "warning", "Oturum bilgisi okunamadı. Devam etmek için yeniden giriş yapın."
            )
            return None
    elif refresh_token == "":
        # The fresh browser read is asynchronous. Never reuse a potentially
        # superseded token from another tab while waiting for its response.
        return session if expires > now else None
    elif session:
        source = session
    else:
        return None
    try:
        refreshed = _refresh(source)
    except AuthUnavailable as exc:
        state[AUTH_RETRY_AT] = now + 30
        state[AUTH_NOTICE_KEY] = ("warning", str(exc))
        return session if expires > now else None
    except AuthError:
        _forget_session()
        state[AUTH_NOTICE_KEY] = (
            "warning", "Oturum süresi doldu. Devam etmek için yeniden giriş yapın."
        )
        return None
    _store_session(refreshed)
    return refreshed


def sign_out(session: dict[str, Any]) -> None:
    _auth_request(
        "POST",
        "logout",
        params={"scope": "local"},
        access_token=str(session.get("access_token") or ""),
    )


def _handle_auth_submission(mode: str, password_key: str) -> None:
    email = str(st.session_state.get("_supabase_auth_email", "")).strip()
    password = str(st.session_state.get(password_key, ""))
    notice: tuple[str, str]

    if not email or not password:
        notice = ("error", "E-posta ve parola alanlarını doldurun.")
    else:
        try:
            if mode == "Yeni hesap":
                session = sign_up(email, password)
                if session is None:
                    notice = (
                        "info",
                        "Doğrulama e-postası gönderilmiş olabilir. E-postanızı doğruladıktan sonra giriş yapın.",
                    )
                else:
                    _store_session(session)
                    notice = ("success", "Hesabınız oluşturuldu ve giriş yapıldı.")
            else:
                _store_session(sign_in(email, password))
                notice = ("success", "Giriş yapıldı.")
        except AuthError as exc:
            notice = ("error", str(exc))

    # The password widget gets a new key after submission, so its old value is
    # discarded by Streamlit instead of remaining in the active form state.
    st.session_state[PASSWORD_WIDGET_GENERATION_KEY] = int(
        st.session_state.get(PASSWORD_WIDGET_GENERATION_KEY, 0)
    ) + 1
    st.session_state.pop(password_key, None)
    st.session_state[AUTH_NOTICE_KEY] = notice


def _handle_sign_out() -> None:
    session = st.session_state.get(AUTH_SESSION_KEY)
    notice = ("success", "Bu oturumdan çıkış yapıldı.")
    if isinstance(session, dict):
        try:
            sign_out(session)
        except AuthError:
            notice = (
                "warning",
                "Bu oturum uygulamadan kaldırıldı; Supabase bağlantısı olmadığı için sunucu oturumu iptal edilemedi.",
            )
    _forget_session()
    st.session_state[AUTH_NOTICE_KEY] = notice


def render_auth_sidebar() -> None:
    import extra_streamlit_components as stx

    state = st.session_state
    state[AUTH_SIDEBAR_ACTIVE] = True
    existing = state.get(AUTH_SESSION_KEY) or {}
    expires = int(existing.get("expires_at") or 0)
    # Remount the reader before expiry. Its initial component value can be
    # stale if another tab has already rotated the browser's refresh token.
    key = AUTH_COOKIE_COMPONENT_KEY
    if state.get(AUTH_RETRY_AT):
        key = f"{key}_retry_{state[AUTH_RETRY_AT]}"
    elif existing and expires <= time.time() + 60:
        key = f"{key}_{expires}"
    cookie_manager = stx.CookieManager(key=key)
    browser_cookie = cookie_manager.get(AUTH_REFRESH_COOKIE)
    session = get_auth_session(refresh_token=browser_cookie or "")
    if state.pop(AUTH_CLEAR_COOKIE_KEY, False):
        # CookieManager.delete sends the browser command before deleting its
        # local dictionary entry, which may not have arrived on this rerun.
        try:
            cookie_manager.delete(AUTH_REFRESH_COOKIE)
        except KeyError:
            pass
        session = None
    elif session and not state.get(AUTH_COOKIE_SYNCED):
        serialized_session = _serialize_auth_cookie(session)
        if browser_cookie != serialized_session:
            cookie_manager.set(
                AUTH_REFRESH_COOKIE,
                serialized_session,
                path="/",
                max_age=AUTH_COOKIE_MAX_AGE_SECONDS,
                secure=True,
                same_site="strict",
            )
        state[AUTH_COOKIE_SYNCED] = True
    with st.sidebar:
        with st.container(border=True):
            st.subheader("Hesap")
            notice = st.session_state.pop(AUTH_NOTICE_KEY, None)
            if isinstance(notice, tuple) and len(notice) == 2:
                level, message = notice
                getattr(st, str(level), st.info)(str(message))

            if session:
                st.caption(f"Giriş yapıldı: {session.get('email') or 'Supabase kullanıcısı'}")
                st.button(
                    "Çıkış yap",
                    key="supabase_sign_out",
                    on_click=_handle_sign_out,
                    width="stretch",
                )
                return

            mode = st.radio(
                "Hesap işlemi",
                ("Giriş", "Yeni hesap"),
                horizontal=True,
                key="_supabase_auth_mode",
            )
            generation = int(st.session_state.get(PASSWORD_WIDGET_GENERATION_KEY, 0))
            password_key = f"_supabase_auth_password_{generation}"
            with st.form("supabase_auth_form"):
                st.text_input("E-posta", key="_supabase_auth_email")
                st.text_input("Parola", type="password", key=password_key)
                st.form_submit_button(
                    "Hesap oluştur" if mode == "Yeni hesap" else "Giriş yap",
                    on_click=_handle_auth_submission,
                    args=(mode, password_key),
                    width="stretch",
                )
