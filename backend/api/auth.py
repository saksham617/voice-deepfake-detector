"""Login: the ``UserId`` dependency every private route uses, and the /auth endpoints.

    GET  /auth/config    is login required, and is sign-up open
    POST /auth/signup    {email, password} -> {token, email}
    POST /auth/login     {email, password} -> {token, email}
    POST /auth/logout    end this session
    GET  /auth/me        who is signed in

Clients send ``Authorization: Bearer <token>``. WebSocket clients that can't set headers
(browsers) send ``{"type": "auth", "token": ...}`` as their first message instead, so the token
never appears in a URL or a server log.

With ``auth.enabled: false`` there are no accounts: everything belongs to user ``None``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, WebSocket
from pydantic import BaseModel
from starlette.requests import HTTPConnection

from backend import accounts
from backend.core import get_config

router = APIRouter(prefix="/auth")

WS_UNAUTHORIZED = 4401
_WS_AUTH_TIMEOUT_SECONDS = 10


def _bearer(conn: HTTPConnection) -> str:
    scheme, _, token = conn.headers.get("authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def _signed_in(conn: HTTPConnection) -> tuple[int, str] | None:
    if not get_config().auth.enabled:
        return None
    user = accounts.user_for_token(_bearer(conn))
    if user is None:
        raise HTTPException(401, "Please sign in.", headers={"WWW-Authenticate": "Bearer"})
    return user


def require_user(user: Annotated[tuple[int, str] | None, Depends(_signed_in)]) -> int | None:
    return user[0] if user else None


UserId = Annotated[int | None, Depends(require_user)]


async def websocket_user(ws: WebSocket) -> tuple[bool, int | None]:
    """(allowed, user id) for an accepted socket. Closes the socket when not allowed."""
    if not get_config().auth.enabled:
        return True, None
    token = _bearer(ws)
    if not token:
        try:
            first = await asyncio.wait_for(ws.receive(), _WS_AUTH_TIMEOUT_SECONDS)
            data = json.loads(first.get("text") or "{}")
            if isinstance(data, dict) and data.get("type") == "auth":
                token = str(data.get("token", ""))
        except (asyncio.TimeoutError, json.JSONDecodeError):
            pass
    user = await asyncio.to_thread(accounts.user_for_token, token)
    if user is None:
        with contextlib.suppress(RuntimeError):  # the client may already have left
            await ws.close(code=WS_UNAUTHORIZED, reason="Please sign in.")
        return False, None
    return True, user[0]


class Credentials(BaseModel):
    email: str
    password: str


class SessionResponse(BaseModel):
    token: str
    email: str


def _start_session(user_id: int, email: str) -> SessionResponse:
    return SessionResponse(token=accounts.create_session(user_id), email=email.strip().lower())


def _require_enabled() -> None:
    if not get_config().auth.enabled:
        raise HTTPException(404, "Login is turned off on this server.")


@router.get("/config")
def auth_config() -> dict:
    cfg = get_config().auth
    return {"login_required": cfg.enabled, "signup_open": cfg.enabled and cfg.signup_open}


@router.post("/signup", dependencies=[Depends(_require_enabled)])
def signup(body: Credentials) -> SessionResponse:
    if not get_config().auth.signup_open:
        raise HTTPException(403, "Sign-up is closed on this server.")
    try:
        user_id = accounts.create_user(body.email, body.password)
    except accounts.AccountError as exc:
        raise HTTPException(400, str(exc)) from None
    return _start_session(user_id, body.email)


@router.post("/login", dependencies=[Depends(_require_enabled)])
def login(body: Credentials) -> SessionResponse:
    try:
        user_id = accounts.check_login(body.email, body.password)
    except accounts.TooManyAttempts as exc:
        raise HTTPException(429, str(exc)) from None
    except accounts.AccountError as exc:
        raise HTTPException(401, str(exc)) from None
    return _start_session(user_id, body.email)


@router.post("/logout", status_code=204)
def logout(conn: HTTPConnection) -> None:
    if get_config().auth.enabled:
        accounts.end_session(_bearer(conn))


@router.get("/me")
def me(user: Annotated[tuple[int, str] | None, Depends(_signed_in)]) -> dict:
    return {"email": user[1] if user else None}
