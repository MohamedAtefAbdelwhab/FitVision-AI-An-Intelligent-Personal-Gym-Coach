"""Purpose: expose secure registration, login, Google sign-in, and session routes."""
from datetime import datetime, timezone
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from google.auth.exceptions import GoogleAuthError, TransportError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies import (
    CSRF_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    get_current_user,
    require_csrf_token,
)
from app.core.config import settings
from app.core.security import create_csrf_token
from app.db.session import get_db
from app.models import User
from app.schemas.auth import (
    AuthResponse,
    CsrfResponse,
    GoogleCredentialRequest,
    LoginRequest,
    RegisterRequest,
    UserPublic,
)
from app.services.auth_service import (
    AccountInactive,
    GoogleLinkRequired,
    InvalidCredentials,
    authenticate_password,
    create_session,
    link_google_identity,
    login_or_register_google_user,
    register_password_user,
    revoke_session,
    verify_google_credential,
)


router = APIRouter()
log = logging.getLogger(__name__)
DbSession = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_user)]


def _new_csrf_token() -> str:
    """Create a random token used only for double-submit CSRF protection."""
    try:
        return create_csrf_token()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="CSRF protection is not configured.") from exc


def _set_csrf_cookie(response: Response, csrf_token: str) -> None:
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        max_age=settings.session_ttl_days * 24 * 60 * 60,
        httponly=False,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )


def _set_session_cookie(response: Response, raw_token: str, expires_at: datetime) -> None:
    now = datetime.now(timezone.utc)
    max_age = max(0, int((expires_at - now).total_seconds()))
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        max_age=max_age,
        expires=expires_at,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )


def _clear_auth_cookies(response: Response) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME, path="/", secure=settings.cookie_secure, httponly=True,
        samesite="lax",
    )
    response.delete_cookie(
        key=CSRF_COOKIE_NAME, path="/", secure=settings.cookie_secure, httponly=False,
        samesite="lax",
    )


def _complete_login(response: Response, db: Session, user: User) -> AuthResponse:
    """Persist a session and return safe user fields plus a rotated CSRF token."""
    raw_token, expires_at = create_session(db, user)
    csrf_token = _new_csrf_token()
    _set_session_cookie(response, raw_token, expires_at)
    _set_csrf_cookie(response, csrf_token)
    return AuthResponse(user=UserPublic.model_validate(user), csrf_token=csrf_token)


@router.get("/csrf", response_model=CsrfResponse)
def issue_csrf_token(response: Response) -> CsrfResponse:
    """Bootstrap the double-submit token before register/login requests."""
    csrf_token = _new_csrf_token()
    _set_csrf_cookie(response, csrf_token)
    return CsrfResponse(csrf_token=csrf_token)


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_csrf_token)],
)
def register(payload: RegisterRequest, response: Response, db: DbSession) -> AuthResponse:
    """Create an account and sign it in; email uniqueness is enforced by PostgreSQL."""
    try:
        user = register_password_user(
            db, str(payload.email), payload.display_name, payload.password
        )
        return _complete_login(response, db, user)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="An account with this email already exists.") from exc


@router.post(
    "/login",
    response_model=AuthResponse,
    dependencies=[Depends(require_csrf_token)],
)
def login(payload: LoginRequest, response: Response, db: DbSession) -> AuthResponse:
    """Authenticate by password and create a fresh opaque session cookie."""
    try:
        user = authenticate_password(db, str(payload.email), payload.password)
    except InvalidCredentials as exc:
        raise HTTPException(status_code=401, detail="Email or password is incorrect.") from exc
    except AccountInactive as exc:
        raise HTTPException(status_code=401, detail="Email or password is incorrect.") from exc
    return _complete_login(response, db, user)


@router.post(
    "/google",
    response_model=AuthResponse,
    dependencies=[Depends(require_csrf_token)],
)
def google_login(
    payload: GoogleCredentialRequest,
    response: Response,
    db: DbSession,
) -> AuthResponse:
    """Verify a Google ID token server-side, then create or authenticate the user."""
    try:
        identity = verify_google_credential(payload.credential)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Google sign-in is not configured.") from exc
    except TransportError as exc:
        # A certificate-fetch/network failure is an infrastructure problem, not a bad token.
        log.warning("Google credential verification is temporarily unavailable (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Could not reach Google to verify sign-in. Please try again.",
        ) from exc
    except (ValueError, GoogleAuthError) as exc:
        reason = "verification_failed"
        if isinstance(exc, ValueError):
            message = str(exc).casefold()
            if "audience" in message:
                reason = "audience_mismatch"
            elif "expired" in message:
                reason = "expired_token"
            elif "early" in message or "clock" in message:
                reason = "clock_skew"
            elif "email" in message:
                reason = "unverified_email"
            else:
                reason = "invalid_token"
        log.warning("Google credential was rejected (%s).", reason)
        raise HTTPException(status_code=401, detail="Google credential is invalid or expired.") from exc

    try:
        user = login_or_register_google_user(db, identity)
        return _complete_login(response, db, user)
    except GoogleLinkRequired as exc:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Sign in to the existing account first, then link Google from account settings.",
        ) from exc
    except AccountInactive as exc:
        db.rollback()
        raise HTTPException(status_code=403, detail="This account is disabled.") from exc
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="This Google account is already linked.") from exc


@router.post(
    "/google/link",
    dependencies=[Depends(require_csrf_token)],
)
def link_google(
    payload: GoogleCredentialRequest,
    db: DbSession,
    user: CurrentUser,
) -> dict[str, bool]:
    """Link Google only after the user has authenticated to the existing account."""
    try:
        identity = verify_google_credential(payload.credential)
        link_google_identity(db, user, identity)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Google sign-in is not configured.") from exc
    except (ValueError, GoogleAuthError) as exc:
        raise HTTPException(status_code=401, detail="Google credential is invalid or expired.") from exc
    except GoogleLinkRequired as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="This Google account is linked elsewhere.") from exc
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="This Google account is linked elsewhere.") from exc
    return {"linked": True}


@router.get("/me", response_model=UserPublic)
def current_user(user: CurrentUser) -> User:
    """Return the authenticated user's public profile."""
    return user


@router.post("/logout", dependencies=[Depends(require_csrf_token)])
def logout(request: Request, response: Response, db: DbSession) -> dict[str, bool]:
    """Revoke the current session and clear browser cookies; safe to call repeatedly."""
    revoke_session(db, request.cookies.get(SESSION_COOKIE_NAME))
    _clear_auth_cookies(response)
    return {"logged_out": True}
