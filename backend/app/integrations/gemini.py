"""Purpose: provide a backend-only Gemini text client that returns validated structured output."""
import json
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.core.config import settings

T = TypeVar("T", bound=BaseModel)
REQUEST_TIMEOUT_MS = 20_000


class GeminiClient:
    """Small synchronous client intended for background jobs or FastAPI threadpools."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        key = api_key or settings.gemini_api_key
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        self._client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
        )
        self._model = model or settings.gemini_text_model

    def generate_structured(
        self,
        prompt: str | list[dict[str, object]],
        response_schema: type[T],
        *,
        system_instruction: str | None = None,
    ) -> T:
        """Ask Gemini for JSON and validate it against the caller's Pydantic schema."""
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
                temperature=0.2,
                system_instruction=system_instruction,
            ),
        )
        if not response.text:
            raise RuntimeError("Gemini returned an empty response")
        return response_schema.model_validate(json.loads(response.text))
