"""Gemini wrapper (streaming + non-streaming). Swap this file to use another LLM."""
from collections.abc import Iterator
from functools import lru_cache

from app import config


class GeminiLLM:
    def __init__(self):
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
                "(free at https://aistudio.google.com/apikey), then restart the API."
            )
        from google import genai

        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.model = config.GEMINI_MODEL

    def _config(self, system: str | None):
        from google.genai import types

        return types.GenerateContentConfig(system_instruction=system, temperature=0.2)

    def generate(self, prompt: str, system: str | None = None) -> str:
        response = self.client.models.generate_content(
            model=self.model, contents=prompt, config=self._config(system)
        )
        return (response.text or "").strip()

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        for chunk in self.client.models.generate_content_stream(
            model=self.model, contents=prompt, config=self._config(system)
        ):
            if chunk.text:
                yield chunk.text


@lru_cache(maxsize=1)
def get_llm() -> GeminiLLM:
    return GeminiLLM()
