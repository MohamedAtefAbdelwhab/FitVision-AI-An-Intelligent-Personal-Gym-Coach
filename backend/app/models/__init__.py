"""Purpose: import every model so metadata and migrations see the full schema."""
from app.models.analysis import Analysis
from app.models.auth_session import AuthSession
from app.models.oauth_account import OAuthAccount
from app.models.user import User

__all__ = ["Analysis", "AuthSession", "OAuthAccount", "User"]
