"""Small, testable Supabase PostgREST client."""

from __future__ import annotations

import logging
import re
from time import perf_counter, sleep
from collections.abc import Mapping, Sequence
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class DatabaseError(RuntimeError):
    """Raised when Supabase rejects or cannot complete an operation."""


LOG = logging.getLogger(__name__)

_POSTGREST_ERROR_CODE = re.compile(r"^[A-Z0-9]{5}$")
_SAFE_POSTGREST_MESSAGE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ,.:'()/_-]{0,199}$")


def _rpc_error_context(response: requests.Response, resource: str) -> str:
    """Expose only a bounded PostgREST code/message for RPC failures."""
    if not resource.startswith("rpc/"):
        return ""
    try:
        payload = response.json()
    except ValueError:
        return ""
    if not isinstance(payload, dict):
        return ""
    code = payload.get("code")
    if not isinstance(code, str) or not _POSTGREST_ERROR_CODE.fullmatch(code):
        return ""
    message = payload.get("message")
    if (
        not isinstance(message, str)
        or not _SAFE_POSTGREST_MESSAGE.fullmatch(message)
        or "token" in message.casefold()
        or "bearer" in message.casefold()
        or "http://" in message.casefold()
        or "https://" in message.casefold()
    ):
        return f" [{code}]"
    return f" [{code}: {message}]"


def _build_session(*, retry_total: int = 4) -> requests.Session:
    if retry_total < 0:
        raise ValueError("retry_total cannot be negative")
    retry = Retry(
        total=retry_total,
        connect=retry_total,
        read=retry_total,
        status=retry_total,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        # POST is intentionally excluded: insert/upsert callers do not have a
        # universal idempotency key and retrying can duplicate history rows.
        allowed_methods=frozenset({"GET", "PATCH", "DELETE"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


class SupabaseRestClient:
    def __init__(
        self,
        url: str,
        service_key: str,
        *,
        timeout: float = 30.0,
        retry_total: int = 4,
        session: requests.Session | None = None,
    ) -> None:
        if not url or not service_key:
            raise ValueError("Supabase URL and service key are required")

        self._base_url = f"{url.rstrip('/')}/rest/v1"
        self._timeout = timeout
        self._session = session or _build_session(retry_total=retry_total)
        self._headers = {
            "apikey": service_key,
            "Content-Type": "application/json",
        }
        # Legacy service_role JWTs require Authorization. New sb_secret keys
        # authenticate through the apikey header and must not be used as JWTs.
        if service_key.count(".") == 2:
            self._headers["Authorization"] = f"Bearer {service_key}"

    def _request(
        self,
        method: str,
        table: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        started_at = perf_counter()
        try:
            response = self._session.request(
                method,
                f"{self._base_url}/{table}",
                params=params,
                json=json,
                headers={**self._headers, **(headers or {})},
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            LOG.warning(
                "Supabase %s %s transport error after %.3fs (%s)",
                method,
                table,
                perf_counter() - started_at,
                type(exc).__name__,
            )
            raise
        elapsed = perf_counter() - started_at
        if not response.ok:
            LOG.warning(
                "Supabase %s %s returned HTTP %d after %.3fs",
                method,
                table,
                response.status_code,
                elapsed,
            )
            raise DatabaseError(
                f"Supabase {method} {table} failed ({response.status_code})"
                f"{_rpc_error_context(response, table)}"
            )
        if not response.content:
            LOG.info(
                "Supabase %s %s completed in %.3fs (0 rows)", method, table, elapsed
            )
            return []
        try:
            payload = response.json()
        except ValueError as exc:
            raise DatabaseError(
                f"Supabase {method} {table} returned invalid JSON"
            ) from exc
        rows = payload if isinstance(payload, list) else [payload]
        LOG.info(
            "Supabase %s %s completed in %.3fs (%d rows)",
            method,
            table,
            elapsed,
            len(rows),
        )
        return rows

    def upsert(
        self,
        table: str,
        records: Sequence[Mapping[str, Any]],
        *,
        on_conflict: str | None = None,
        return_representation: bool = True,
        retry_on_timeout: bool = False,
    ) -> list[dict[str, Any]]:
        if not records:
            return []
        if retry_on_timeout and not on_conflict:
            raise ValueError("Timeout retries require an idempotent conflict key")

        params = {"on_conflict": on_conflict} if on_conflict else None
        return_preference = "representation" if return_representation else "minimal"
        headers = {
            "Prefer": f"resolution=merge-duplicates,return={return_preference}"
        }
        attempts = 2 if retry_on_timeout else 1
        for attempt in range(attempts):
            try:
                return self._request(
                    "POST",
                    table,
                    params=params,
                    json=list(records),
                    headers=headers,
                )
            except (requests.Timeout, requests.ConnectionError):
                if attempt + 1 >= attempts:
                    raise
                LOG.warning(
                    "Retrying timed-out Supabase upsert for %s with conflict key %s",
                    table,
                    on_conflict,
                )
                sleep(1)
        return []

    def insert(
        self,
        table: str,
        records: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Insert records without allowing a conflict to overwrite history."""
        if not records:
            return []
        return self._request(
            "POST",
            table,
            json=list(records),
            headers={"Prefer": "return=representation"},
        )

    def update(
        self,
        table: str,
        values: Mapping[str, Any],
        *,
        filters: Mapping[str, str | int | float | bool],
    ) -> list[dict[str, Any]]:
        """Patch existing rows without invoking insert constraints."""
        if not values:
            raise ValueError("Update requires at least one value")
        if not filters:
            raise ValueError("Update requires at least one filter")
        return self._request(
            "PATCH",
            table,
            params=filters,
            json=dict(values),
            headers={"Prefer": "return=representation"},
        )

    def select(
        self,
        table: str,
        *,
        columns: str = "*",
        filters: Mapping[str, str | int | float | bool] | None = None,
        limit: int | None = None,
        offset: int | None = None,
        order: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"select": columns}
        if filters:
            params.update(filters)
        if limit is not None:
            params["limit"] = limit
        if offset is not None:
            params["offset"] = offset
        if order:
            params["order"] = order
        return self._request("GET", table, params=params)

    def count(
        self,
        table: str,
        *,
        filters: Mapping[str, str | int | float | bool] | None = None,
    ) -> int:
        """Return an exact PostgREST row count without downloading the rows."""
        if not table or "/" in table:
            raise ValueError("Table name is invalid")
        params: dict[str, Any] = {"select": "id"}
        if filters:
            params.update(filters)
        started_at = perf_counter()
        try:
            response = self._session.request(
                "GET",
                f"{self._base_url}/{table}",
                params=params,
                headers={**self._headers, "Prefer": "count=exact", "Range": "0-0"},
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            LOG.warning(
                "Supabase GET %s count transport error after %.3fs (%s)",
                table,
                perf_counter() - started_at,
                type(exc).__name__,
            )
            raise
        elapsed = perf_counter() - started_at
        if not response.ok:
            LOG.warning(
                "Supabase GET %s count returned HTTP %d after %.3fs",
                table,
                response.status_code,
                elapsed,
            )
            raise DatabaseError(
                f"Supabase GET {table} count failed ({response.status_code})"
            )
        content_range = response.headers.get("Content-Range", "")
        _, separator, total = content_range.rpartition("/")
        if not separator or not total.isdigit():
            raise DatabaseError(f"Supabase GET {table} returned an invalid row count")
        row_count = int(total)
        LOG.info(
            "Supabase GET %s count completed in %.3fs (%d rows)",
            table,
            elapsed,
            row_count,
        )
        return row_count

    def rpc(
        self,
        function: str,
        params: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Call a PostgREST RPC; list responses are required by this client."""
        if not function or "/" in function:
            raise ValueError("RPC function name is invalid")
        return self._request("POST", f"rpc/{function}", json=dict(params or {}))

    def select_all(
        self,
        table: str,
        *,
        columns: str = "*",
        filters: Mapping[str, str | int | float | bool] | None = None,
        order: str | None = None,
        page_size: int = 1_000,
    ) -> list[dict[str, Any]]:
        if page_size < 1 or page_size > 1_000:
            raise ValueError("page_size must be between 1 and 1000")
        # Offset pagination is only deterministic with an explicit order.
        # Supabase tables in this project expose an integer `id` primary key;
        # callers for tables without one must provide their own order.
        effective_order = order or "id.asc"

        rows: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = self.select(
                table,
                columns=columns,
                filters=filters,
                limit=page_size,
                offset=offset,
                order=effective_order,
            )
            rows.extend(page)
            if len(page) < page_size:
                return rows
            offset += page_size

    def delete(
        self,
        table: str,
        *,
        filters: Mapping[str, str | int | float | bool],
    ) -> None:
        if not filters:
            raise ValueError("Delete requires at least one filter")
        self._request("DELETE", table, params=filters)


class PublicSupabaseRestClient(SupabaseRestClient):
    """Query-only client for the deployed Streamlit UI."""

    def insert(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise PermissionError("Public Supabase client is read-only")

    def upsert(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise PermissionError("Public Supabase client is read-only")

    def update(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise PermissionError("Public Supabase client is read-only")

    def delete(self, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("Public Supabase client is read-only")


class AuthenticatedSupabaseRestClient(SupabaseRestClient):
    """RLS-scoped client using a user's Supabase access token."""

    def __init__(self, url: str, anon_key: str, access_token: str, **kwargs: Any) -> None:
        super().__init__(url, anon_key, **kwargs)
        if not access_token:
            raise ValueError("Supabase access token is required")
        self._headers["Authorization"] = f"Bearer {access_token}"
