"""Purpose: provide reusable authentication and CSRF dependencies to API routes."""
import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, WebSocket, WebSocketException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import is_valid_csrf_token
from app.db.session import get_db
from app.models import User
from app.services.auth_service import get_user_from_session


SESSION_COOKIE_NAME = "fitvision_session"
CSRF_COOKIE_NAME = "fitvision_csrf"


def get_current_user(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> User:
    """Resolve and return the active user represented by the session cookie."""
    user = get_user_from_session(db, request.cookies.get(SESSION_COOKIE_NAME))
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def require_csrf_token(
    request: Request,
    csrf_header: Annotated[str | None, Header(alias="X-CSRF-Token")] = None,
) -> None:
    """Require matching cookie/header tokens for browser state-changing requests."""
    csrf_cookie = request.cookies.get(CSRF_COOKIE_NAME)
    if (not csrf_cookie or not csrf_header
            or not secrets.compare_digest(csrf_cookie, csrf_header)
            or not is_valid_csrf_token(csrf_cookie)):
        raise HTTPException(status_code=403, detail="CSRF validation failed.")


def get_current_websocket_user(
    websocket: WebSocket,
    db: Annotated[Session, Depends(get_db)],
) -> User:
    """Authenticate a browser WebSocket by session cookie and exact allowed Origin.

    Browser WebSocket APIs cannot set the application's CSRF header. Checking Origin
    prevents another website from opening an authenticated socket with the user's cookie.
    """
    origin = websocket.headers.get("origin")
    allowed_origin = settings.frontend_origin.rstrip("/")
    if not origin or not secrets.compare_digest(origin, allowed_origin):
        raise WebSocketException(code=1008, reason="WebSocket origin is not allowed")

    user = get_user_from_session(db, websocket.cookies.get(SESSION_COOKIE_NAME))
    if user is None:
        raise WebSocketException(code=1008, reason="Authentication required")
    return user
