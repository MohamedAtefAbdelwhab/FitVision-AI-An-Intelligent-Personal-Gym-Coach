"""Purpose: validate authentication inputs and expose only safe user fields."""
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator
from uuid import UUID


class UserPublic(BaseModel):
    """Public account view; never includes password or session data."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: EmailStr
    display_name: str


class AuthResponse(BaseModel):
    """Successful login response; authentication itself stays in HttpOnly cookie."""

    user: UserPublic
    csrf_token: str


class RegisterRequest(BaseModel):
    """Create an email/password account with bounded input sizes."""

    email: EmailStr
    display_name: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("display_name")
    @classmethod
    def clean_display_name(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("Display name cannot be blank.")
        return cleaned


class LoginRequest(BaseModel):
    """Email/password credentials for an existing account."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class GoogleCredentialRequest(BaseModel):
    """Google Identity Services ID token; backend verifies its signature/audience."""

    credential: str = Field(min_length=1, max_length=8192)


class CsrfResponse(BaseModel):
    """CSRF token mirrored in a readable cookie for the frontend request header."""

    csrf_token: str
