"""Purpose: synthesize a saved report transcript as WAV audio using Gemini's TTS model."""
import base64

from google import genai
from google.genai import types

from app.core.config import settings

REQUEST_TIMEOUT_MS = 45_000


class GeminiTTSClient:
    """Generate a complete WAV for post-workout playback; this is not real-time coaching."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        key = api_key or settings.gemini_api_key
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        self._client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=REQUEST_TIMEOUT_MS,
                # The SDK retries transient 5xx/429 responses five times by default;
                # those retries can outlive the browser's audio-generation timeout.
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self._model = model or settings.gemini_tts_model

    def synthesize_wav(self, text: str, voice: str | None = None) -> bytes:
        """Return WAV bytes; callers decide how to store and authorize playback."""
        transcript = text.strip()
        if not transcript:
            raise ValueError("TTS text must not be empty")
        interaction = self._client.interactions.create(
            model=self._model,
            input=[{
                "type": "user_input",
                "content": [{
                    "type": "text",
                    "text": transcript,
                    "annotations": [{
                        "type": "speech_metadata",
                        "style": "Speak naturally in Egyptian Arabic, warmly and clearly, at a moderate pace. Read the text verbatim.",
                    }],
                }],
            }],
            response_format={"type": "audio"},
            generation_config={
                "speech_config": [{"voice": voice or settings.gemini_tts_voice}],
            },
        )
        audio = getattr(interaction, "output_audio", None)
        encoded = getattr(audio, "data", None)
        if not encoded:
            raise RuntimeError("Gemini TTS returned no audio data")
        return base64.b64decode(encoded)
