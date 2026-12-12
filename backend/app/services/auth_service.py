"""Purpose: implement password, Google identity, and revocable session operations."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, joinedload

from app.core.config import settings
from app.models import AuthSession, OAuthAccount, User


password_hasher = PasswordHasher()
# Allow only a small clock offset when validating Google-issued ID tokens.
GOOGLE_ID_TOKEN_CLOCK_SKEW_SECONDS = 60
# A dummy hash makes unknown-email login attempts perform an Argon2 verification too.
DUMMY_PASSWORD_HASH = password_hasher.hash("not-a-real-fitvision-account")


class InvalidCredentials(Exception):
    """Raised for either an unknown email or a wrong password."""


class AccountInactive(Exception):
    """Raised when an account has been disabled by an administrator."""


class GoogleLinkRequired(Exception):
    """Raised when a verified Google email already belongs to a password account."""


@dataclass(frozen=True)
class GoogleIdentity:
    """Small verified identity object; provider tokens are never persisted."""

    subject: str
    email: str
    display_name: str


def normalize_email(email: str) -> str:
    """Normalize email for consistent unique-account lookup."""
    return email.strip().casefold()


def hash_password(password: str) -> str:
    """Hash a password using Argon2id defaults from argon2-cffi."""
    return password_hasher.hash(password)


def _verify_hash(password_hash: str, password: str) -> bool:
    try:
        return password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def authenticate_password(db: Session, email: str, password: str) -> User:
    """Verify credentials without revealing whether an email exists."""
    normalized = normalize_email(email)
    user = db.scalar(select(User).where(User.email == normalized))
    valid = _verify_hash(user.password_hash, password) if user and user.password_hash else False
    if not user or not user.password_hash:
        _verify_hash(DUMMY_PASSWORD_HASH, password)
    if not user or not valid:
        raise InvalidCredentials
    if not user.is_active:
        raise AccountInactive
    if user.password_hash and password_hasher.check_needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
        db.commit()
    return user


def register_password_user(db: Session, email: str, display_name: str, password: str) -> User:
    """Add a password user and flush to reserve its unique email in this transaction."""
    user = User(
        email=normalize_email(email),
        display_name=display_name,
        password_hash=hash_password(password),
    )
    db.add(user)
    db.flush()
    return user


def _token_digest(raw_token: str) -> str:
    """Persist only a one-way digest, never the bearer cookie value itself."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_session(db: Session, user: User) -> tuple[str, datetime]:
    """Create a random, revocable server-side session and return its raw cookie token."""
    raw_token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=settings.session_ttl_days)
    db.add(AuthSession(
        user_id=user.id,
        token_hash=_token_digest(raw_token),
        expires_at=expires_at,
    ))
    # Opportunistically remove old rows; sessions expire even if this cleanup is delayed.
    db.execute(delete(AuthSession).where(
        (AuthSession.expires_at < now - timedelta(days=30))
        | (AuthSession.revoked_at < now - timedelta(days=30))
    ))
    db.commit()
    return raw_token, expires_at


def get_user_from_session(db: Session, raw_token: str | None) -> User | None:
    """Resolve a cookie token to an active, non-expired user."""
    if not raw_token:
        return None
    session = db.scalar(
        select(AuthSession)
        .options(joinedload(AuthSession.user))
        .where(AuthSession.token_hash == _token_digest(raw_token))
    )
    if not session or session.revoked_at is not None:
        return None
    now = datetime.now(timezone.utc)
    expires_at = session.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= now or not session.user.is_active:
        return None
    return session.user


def revoke_session(db: Session, raw_token: str | None) -> None:
    """Revoke the matching session without revealing whether it existed."""
    if not raw_token:
        return
    session = db.scalar(select(AuthSession).where(
        AuthSession.token_hash == _token_digest(raw_token)
    ))
    if session and session.revoked_at is None:
        session.revoked_at = datetime.now(timezone.utc)
        db.commit()


def verify_google_credential(credential: str) -> GoogleIdentity:
    """Validate Google signature, issuer, expiry, and configured client audience."""
    if not settings.google_client_id:
        raise RuntimeError("Google sign-in is not configured.")
    claims = id_token.verify_oauth2_token(
        credential,
        google_requests.Request(),
        audience=settings.google_client_id,
        clock_skew_in_seconds=GOOGLE_ID_TOKEN_CLOCK_SKEW_SECONDS,
    )
    email = claims.get("email")
    subject = claims.get("sub")
    if not email or not subject or claims.get("email_verified") is not True:
        raise ValueError("Google identity is missing a verified email.")
    return GoogleIdentity(
        subject=str(subject),
        email=normalize_email(str(email)),
        display_name=str(claims.get("name") or str(email).split("@")[0])[:80],
    )


def login_or_register_google_user(db: Session, identity: GoogleIdentity) -> User:
    """Find a linked Google user or create a new account without unsafe email linking."""
    account = db.scalar(select(OAuthAccount).where(
        OAuthAccount.provider == "google",
        OAuthAccount.provider_user_id == identity.subject,
    ))
    if account:
        if not account.user.is_active:
            raise AccountInactive
        return account.user

    email_owner = db.scalar(select(User).where(User.email == identity.email))
    if email_owner:
        # Explicit linking after password sign-in prevents claiming an existing account.
        raise GoogleLinkRequired

    user = User(email=identity.email, display_name=identity.display_name)
    db.add(user)
    db.flush()
    db.add(OAuthAccount(
        user_id=user.id,
        provider="google",
        provider_user_id=identity.subject,
    ))
    return user


def link_google_identity(db: Session, user: User, identity: GoogleIdentity) -> None:
    """Attach a verified Google subject to the already authenticated account."""
    existing = db.scalar(select(OAuthAccount).where(
        OAuthAccount.provider == "google",
        OAuthAccount.provider_user_id == identity.subject,
    ))
    if existing and existing.user_id != user.id:
        raise GoogleLinkRequired
    if not existing:
        db.add(OAuthAccount(
            user_id=user.id,
            provider="google",
            provider_user_id=identity.subject,
        ))
        db.commit()
