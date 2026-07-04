"""
gemini_client.py

Gemini 2.5 Flash implementation of AIClient.
The ONLY file that knows Gemini's SDK/wire format.
"""

import json
import os
import time
from typing import Callable, Optional

from .base_client import AIClient, AIResponse


class GeminiClient(AIClient):
    def __init__(self, config: dict, transport: Optional[Callable] = None):
        """
        config   : parsed config/ai/gemini.json
        transport: optional injectable callable for testing.
                   Signature: (prompt, config) -> (success, text, error)
                   If None, uses the real google-genai SDK.
        """
        self.config = config
        self._transport = transport

        api_key_var = config.get("api_key_env_var", "GEMINI_API_KEY")
        self.api_key = os.environ.get(api_key_var)

    def generate(self, prompt: str, *, temperature=None, max_output_tokens=None) -> AIResponse:
        model = self.config["model"]
        temperature = temperature if temperature is not None else self.config.get("temperature", 0.1)
        max_tokens = max_output_tokens or self.config.get("max_output_tokens", 8192)
        timeout = self.config.get("timeout_seconds", 60)
        retry_policy = self.config.get("retry_policy", {})
        max_retries = retry_policy.get("max_retries", 2)
        backoff = retry_policy.get("backoff_seconds", 2)
        multiplier = retry_policy.get("backoff_multiplier", 2)

        if not self.api_key:
            return AIResponse(
                success=False,
                provider="gemini",
                model=model,
                error=f"Missing API key — env var '{self.config.get('api_key_env_var')}' not set"
            )

        start = time.monotonic()
        last_error = None

        for attempt in range(1, max_retries + 2):
            try:
                if self._transport:
                    success, text, error = self._transport(prompt, self.config)
                else:
                    success, text, error = self._real_gemini_call(
                        prompt, model, temperature, max_tokens, timeout
                    )

                latency_ms = (time.monotonic() - start) * 1000

                if success:
                    parsed = self._try_parse_json(text)
                    return AIResponse(
                        success=True,
                        text=text,
                        parsed_json=parsed,
                        model=model,
                        provider="gemini",
                        latency_ms=latency_ms,
                        attempt_count=attempt,
                    )
                else:
                    last_error = error
                    if attempt <= max_retries:
                        time.sleep(backoff * (multiplier ** (attempt - 1)))

            except Exception as e:
                last_error = str(e)
                if attempt <= max_retries:
                    time.sleep(backoff * (multiplier ** (attempt - 1)))

        latency_ms = (time.monotonic() - start) * 1000
        return AIResponse(
            success=False,
            provider="gemini",
            model=model,
            latency_ms=latency_ms,
            attempt_count=max_retries + 1,
            error=last_error,
        )

    def _real_gemini_call(self, prompt, model, temperature, max_tokens, timeout):
        """Real Gemini API call using google-genai SDK."""
        try:
            from google import genai
            from google.genai import types

            # Gemini 2.5 models spend part of max_output_tokens on internal
            # "thinking" before writing the visible response. For a
            # deterministic extraction task (no multi-step reasoning needed),
            # that budget is wasted and can silently truncate the JSON output.
            # Disabling it (thinking_budget=0) keeps the full token budget
            # available for the actual response.
            thinking_budget = self.config.get("thinking_budget", 0)

            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    response_mime_type="application/json",
                    thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
                ),
            )
            text = response.text
            return True, text, None
        except Exception as e:
            return False, "", str(e)

    def _try_parse_json(self, text: str) -> Optional[dict]:
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            # Try to extract JSON from the text if it's wrapped in markdown
            import re
            match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
            if match:
                try:
                    return json.loads(match.group(1))
                except Exception:
                    pass
            return None
