"""Google Gemini API client for structured Socratic tutoring responses."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import requests

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_RETRY_COUNT = 1
GEMINI_RETRY_BACKOFF_SECONDS = 0.25
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "message": {"type": "STRING"},
        "is_correct": {
            "type": "STRING",
            "enum": ["true", "false", "partial"],
        },
        "action_type": {
            "type": "STRING",
            "enum": [
                "hint",
                "clarifying_question",
                "summary",
                "solution_reveal",
                "redirect",
            ],
        },
        "understanding_label": {
            "type": "STRING",
            "enum": [
                "Demonstrated Understanding",
                "Developing",
                "Getting Started",
            ],
            "nullable": True,
        },
        "next_step": {
            "type": "STRING",
            "nullable": True,
        },
    },
    "required": [
        "message",
        "is_correct",
        "action_type",
        "understanding_label",
        "next_step",
    ],
}


class AIProviderError(Exception):
    """Raised when the Gemini API cannot be reached, lacks credentials, or fails."""


class GeminiClient:
    """Thin wrapper around the Google Gemini REST API (free-tier compatible)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: int = 20,
    ) -> None:
        self._explicit_api_key = api_key
        self._explicit_model = model
        self.timeout_seconds = timeout_seconds

    @property
    def api_key(self) -> str:
        key = (
            self._explicit_api_key
            if self._explicit_api_key is not None
            else os.environ.get("GEMINI_API_KEY", "")
        ).strip()
        if not key or key == "your_gemini_api_key_here":
            raise AIProviderError("GEMINI_API_KEY is not configured on the server.")
        return key

    @property
    def model(self) -> str:
        model = (
            self._explicit_model
            if self._explicit_model is not None
            else os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        ).strip()
        return model or DEFAULT_GEMINI_MODEL

    def generate_structured_response(
        self,
        system_instruction: str,
        contents: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Call Gemini generateContent and return parsed JSON matching RESPONSE_SCHEMA."""
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        payload = {
            "systemInstruction": {
                "parts": [{"text": system_instruction}],
            },
            "contents": contents,
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": RESPONSE_SCHEMA,
            },
        }

        response = None
        for attempt in range(GEMINI_RETRY_COUNT + 1):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except requests.Timeout as exc:
                if attempt < GEMINI_RETRY_COUNT:
                    time.sleep(GEMINI_RETRY_BACKOFF_SECONDS)
                    continue
                raise AIProviderError("Gemini API request timed out.") from exc
            except requests.RequestException as exc:
                if attempt < GEMINI_RETRY_COUNT:
                    time.sleep(GEMINI_RETRY_BACKOFF_SECONDS)
                    continue
                raise AIProviderError("Network error calling Gemini API.") from exc

            if response.status_code in RETRYABLE_STATUS_CODES and attempt < GEMINI_RETRY_COUNT:
                time.sleep(GEMINI_RETRY_BACKOFF_SECONDS)
                continue
            break

        if response is None:
            raise AIProviderError("Gemini API did not return a response.")
        if response.status_code == 429:
            raise AIProviderError("Gemini API quota exceeded (429).")
        if response.status_code in (401, 403):
            raise AIProviderError("Gemini API authentication failed.")
        if response.status_code >= 400:
            raise AIProviderError(f"Gemini API returned HTTP {response.status_code}.")

        try:
            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise AIProviderError("Gemini API returned no candidates.")
            parts = (candidates[0].get("content") or {}).get("parts") or []
            raw_text = "".join(part.get("text", "") for part in parts).strip()
            if not raw_text:
                raise AIProviderError("Gemini API returned empty content.")
            parsed = json.loads(raw_text)
        except (ValueError, KeyError, TypeError) as exc:
            raise AIProviderError(f"Invalid JSON response from Gemini API: {exc}") from exc

        if not isinstance(parsed, dict) or "message" not in parsed:
            raise AIProviderError("Gemini JSON response missing required fields.")

        return parsed
