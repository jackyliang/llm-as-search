from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import httpx


class OpenRouterError(Exception):
    """Error from the OpenRouter API."""

    def __init__(self, status_code: int, message: str, response_body: str = ""):
        self.status_code = status_code
        self.message = message
        self.response_body = response_body
        super().__init__(f"OpenRouter API error {status_code}: {message}")


@dataclass
class LLMResponse:
    content: str  # raw text content from the model
    input_tokens: int  # prompt tokens used
    output_tokens: int  # completion tokens used
    latency_ms: float  # wall-clock time for the API call
    model: str  # model ID that was actually used
    cost: float  # estimated cost in USD


class OpenRouterClient:
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

    RETRYABLE_STATUS_CODES = {429, 500, 502, 503}

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(300.0),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/llm-as-search",
            },
        )

    async def complete(
        self,
        model: str,
        messages: list[dict],
        response_format: dict | None = None,
        temperature: float | None = None,
        max_tokens: int = 1024,
        max_retries: int = 2,
        input_cost_per_million: float = 0.0,
        output_cost_per_million: float = 0.0,
    ) -> LLMResponse:
        body: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature if temperature is not None else 0,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            body["response_format"] = response_format

        last_status: int | None = None
        last_body: str = ""

        start = time.monotonic()

        for attempt in range(max_retries + 1):
            try:
                response = await self.client.post(self.BASE_URL, json=body)
            except httpx.HTTPError as exc:
                # Network-level errors (timeouts, connection refused, etc.)
                if attempt < max_retries:
                    await asyncio.sleep(2**attempt)
                    continue
                raise OpenRouterError(
                    status_code=0,
                    message=f"HTTP request failed: {exc}",
                    response_body="",
                ) from exc

            last_status = response.status_code
            last_body = response.text

            if response.status_code == 200:
                break

            if response.status_code not in self.RETRYABLE_STATUS_CODES:
                elapsed_ms = (time.monotonic() - start) * 1000
                raise OpenRouterError(
                    status_code=response.status_code,
                    message=f"Non-retryable error after {elapsed_ms:.0f}ms",
                    response_body=last_body,
                )

            if attempt < max_retries:
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")
                    if retry_after is not None:
                        try:
                            wait = float(retry_after)
                        except ValueError:
                            wait = float(2**attempt)
                    else:
                        wait = float(2**attempt)
                else:
                    wait = float(2**attempt)
                await asyncio.sleep(wait)
        else:
            # All retries exhausted
            elapsed_ms = (time.monotonic() - start) * 1000
            raise OpenRouterError(
                status_code=last_status or 0,
                message=f"All {max_retries + 1} attempts failed after {elapsed_ms:.0f}ms",
                response_body=last_body,
            )

        elapsed_ms = (time.monotonic() - start) * 1000

        data = response.json()

        # Extract content (some models return null content)
        content = data["choices"][0]["message"].get("content") or ""

        # Extract token usage, falling back to rough estimates
        usage = data.get("usage") or {}
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")

        if input_tokens is None:
            total_chars = sum(len(m.get("content", "")) for m in messages)
            input_tokens = total_chars // 4

        if output_tokens is None:
            output_tokens = len(content) // 4

        # Calculate cost
        cost = (
            input_tokens * input_cost_per_million
            + output_tokens * output_cost_per_million
        ) / 1_000_000

        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=elapsed_ms,
            model=data.get("model", model),
            cost=cost,
        )

    async def close(self):
        await self.client.aclose()

    async def __aenter__(self) -> OpenRouterClient:
        return self

    async def __aexit__(self, *args) -> None:
        await self.close()
