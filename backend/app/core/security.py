"""Purpose: create and verify signed browser CSRF tokens."""
import hashlib
import hmac
import secrets

from app.core.config import settings


def create_csrf_token() -> str:
    """Create a signed double-submit token; a predictable cookie cannot be forged."""
    secret = settings.csrf_secret.encode("utf-8")
    if len(secret) < 32:
        raise RuntimeError("CSRF_SECRET must contain at least 32 bytes.")
    nonce = secrets.token_urlsafe(32)
    signature = hmac.new(secret, nonce.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{nonce}.{signature}"


def is_valid_csrf_token(token: str) -> bool:
    """Check token shape and HMAC signature using constant-time comparison."""
    secret = settings.csrf_secret.encode("utf-8")
    if len(secret) < 32 or "." not in token:
        return False
    nonce, signature = token.rsplit(".", 1)
    if not nonce or len(signature) != 64:
        return False
    expected = hmac.new(secret, nonce.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)
