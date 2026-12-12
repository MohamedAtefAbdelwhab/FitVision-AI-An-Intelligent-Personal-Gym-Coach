"""Purpose: load backend settings from the backend environment file and process environment."""
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = ""
    google_client_id: str = ""
    csrf_secret: str = ""
    app_env: Literal["development", "production"] = "development"
    session_ttl_days: int = Field(default=7, ge=1, le=30)
    cookie_secure: bool = False
    gemini_api_key: str = ""
    gemini_text_model: str = "gemini-3.5-flash-lite"
    gemini_tts_model: str = "gemini-3.8-flash-tts"
    gemini_tts_voice: str = "Kore"
    frontend_origin: str = "http://localhost:5173"
    upload_temp_dir: str = "./tmp/uploads"
    max_upload_mb: int = 150

    @model_validator(mode="after")
    def enforce_production_security(self) -> "Settings":
        """Fail closed when a production deployment omits browser security settings."""
        if self.app_env == "production":
            if not self.cookie_secure:
                raise ValueError("COOKIE_SECURE must be true in production.")
            if len(self.csrf_secret.encode("utf-8")) < 32:
                raise ValueError("CSRF_SECRET must contain at least 32 bytes in production.")
        return self


settings = Settings()
