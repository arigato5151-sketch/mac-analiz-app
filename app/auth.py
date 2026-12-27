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
AUTH_NOTICE_KEY = "_supabase_auth_notice"
PASSWORD_WIDGET_GENERATION_KEY = "_supabase_auth_password_generation"
AUTH_TIMEOUT_SECONDS = 10.0
AUTH_COOKIE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60


class AuthError(RuntimeError):
    """Safe, user-facing authentication error without provider response details."""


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
        raise AuthError("Supabase Auth servisine ulaşılamadı. Biraz sonra yeniden deneyin.") from None

    try:
        decoded = response.json()
    except ValueError:
        decoded = {}
    result = decoded if isinstance(decoded, dict) else {}

    if not response.ok:
        error_code = str(result.get("code") or result.get("error_code") or "")
        if response.status_code == 429:
            message = "Çok fazla deneme yapıldı. Birkaç dakika sonra yeniden deneyin."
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
        raise AuthError("Oturum yenilenemedi. Yeniden giriş yapın.")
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
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not data.get("refresh_token"):
        return None
    session = {"refresh_token": str(data["refresh_token"])}
    if data.get("user_id"):
        session["user_id"] = str(data["user_id"])
    return session


def get_auth_session(*, refresh_token: str | None = None) -> dict[str, Any] | None:
    """Return the current session, restoring it from the browser after a reload."""
    if st.session_state.get(AUTH_CLEAR_COOKIE_KEY):
        return None
    session = st.session_state.get(AUTH_SESSION_KEY)
    if not isinstance(session, dict):
        cookie_value = refresh_token or st.context.cookies.get(AUTH_REFRESH_COOKIE)
        if not cookie_value:
            return None
        session = _session_from_auth_cookie(str(cookie_value))
        if session is None:
            st.session_state[AUTH_CLEAR_COOKIE_KEY] = True
            st.session_state[AUTH_NOTICE_KEY] = (
                "warning",
                "Oturum bilgisi okunamadı. Devam etmek için yeniden giriş yapın.",
            )
            return None
        if (
            not session.get("access_token")
            or int(session.get("expires_at") or 0) <= int(time.time()) + 60
        ):
            try:
                session = _refresh(session)
            except AuthError:
                st.session_state[AUTH_CLEAR_COOKIE_KEY] = True
                st.session_state[AUTH_NOTICE_KEY] = (
                    "warning",
                    "Oturum yenilenemedi. Devam etmek için yeniden giriş yapın.",
                )
                return None
        st.session_state[AUTH_SESSION_KEY] = session
        return session
    if int(session.get("expires_at") or 0) > int(time.time()) + 60:
        return session

    try:
        refreshed = _refresh(session)
    except AuthError:
        st.session_state.pop(AUTH_SESSION_KEY, None)
        st.session_state[AUTH_CLEAR_COOKIE_KEY] = True
        st.session_state[AUTH_NOTICE_KEY] = (
            "warning",
            "Oturum süresi doldu. Devam etmek için yeniden giriş yapın.",
        )
        return None
    st.session_state[AUTH_SESSION_KEY] = refreshed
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
                    st.session_state[AUTH_SESSION_KEY] = session
                    notice = ("success", "Hesabınız oluşturuldu ve giriş yapıldı.")
            else:
                st.session_state[AUTH_SESSION_KEY] = sign_in(email, password)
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
    st.session_state.pop(AUTH_SESSION_KEY, None)
    st.session_state[AUTH_CLEAR_COOKIE_KEY] = True
    st.session_state[AUTH_NOTICE_KEY] = notice


def render_auth_sidebar() -> None:
    import extra_streamlit_components as stx

    cookie_manager = stx.CookieManager(key=AUTH_COOKIE_COMPONENT_KEY)
    session = get_auth_session(refresh_token=cookie_manager.get(AUTH_REFRESH_COOKIE))
    if st.session_state.pop(AUTH_CLEAR_COOKIE_KEY, False):
        cookie_manager.delete(AUTH_REFRESH_COOKIE)
        session = None
    elif session:
        serialized_session = _serialize_auth_cookie(session)
        if cookie_manager.get(AUTH_REFRESH_COOKIE) != serialized_session:
            cookie_manager.set(
                AUTH_REFRESH_COOKIE,
                serialized_session,
                path="/",
                max_age=AUTH_COOKIE_MAX_AGE_SECONDS,
                secure=True,
                same_site="strict",
            )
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
