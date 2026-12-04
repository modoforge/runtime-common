"""Bearer authentication helpers for runtime server applications."""

from __future__ import annotations

from hmac import compare_digest

from modoforge_runtime_protocol.server import bearer_authorization

from .errors import UnauthorizedError


def authorize_bearer(authorization: str | None, auth_token: str | None) -> None:
    if auth_token is None:
        return
    expected = bearer_authorization(auth_token)
    if authorization is None or not compare_digest(authorization, expected):
        raise UnauthorizedError("invalid bearer token")


__all__ = ["authorize_bearer"]
