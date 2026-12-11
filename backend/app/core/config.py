"""Purpose: load backend settings from environment variables without exposing secrets to the frontend."""
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = ""
    session_secret: str = "development-only-change-me"
    gemini_api_key: str = ""
    gemini_text_model: str = "gemini-3.8-flash"
    gemini_tts_model: str = "gemini-3.8-flash-tts"
    gemini_tts_voice: str = "Kore"
    frontend_origin: str = "http://localhost:5173"
    upload_temp_dir: str = "./tmp/uploads"
    max_upload_mb: int = 150

settings = Settings()
