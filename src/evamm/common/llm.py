"""Dependency-free OpenAI-compatible HTTP client, structured JSON client, and token ledger."""

from __future__ import annotations

import base64
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .prompts import REPAIR_PROMPT
from .utils import DEFAULT_API_BASE_URL, read_json, write_json

_RETRYABLE_HTTP_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})


def post_json(
    path: str,
    payload: dict[str, Any],
    timeout: int,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    max_attempts: int | None = 2,
    on_retry: Callable[[int, float, str], None] | None = None,
) -> dict[str, Any]:
    """POST JSON to an OpenAI-compatible endpoint with bounded retry and backoff."""
    if max_attempts is not None and max_attempts < 1:
        raise ValueError("max_attempts must be positive or None")
    resolved_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
    resolved_base_url = (base_url or os.getenv("OPENAI_BASE_URL") or DEFAULT_API_BASE_URL).rstrip(
        "/"
    )
    normalized_path = path if path.startswith("/") else f"/{path}"
    headers = {"Content-Type": "application/json"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"
    request = urllib.request.Request(
        f"{resolved_base_url}{normalized_path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    attempt = 0
    while True:
        attempt += 1
        try:
            with urllib.request.urlopen(
                request, timeout=timeout, context=ssl.create_default_context()
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code not in _RETRYABLE_HTTP_CODES or (
                max_attempts is not None and attempt >= max_attempts
            ):
                raise RuntimeError(f"API HTTP {exc.code}: {detail}") from exc
            error = f"HTTP {exc.code}: {detail}"
        except (urllib.error.URLError, TimeoutError, ssl.SSLError) as exc:
            if max_attempts is not None and attempt >= max_attempts:
                raise RuntimeError(
                    f"API connection failed after {attempt} attempts: {exc}"
                ) from exc
            error = str(exc)
        delay = float(min(2 ** min(attempt - 1, 6), 60))
        if on_retry is not None:
            on_retry(attempt, delay, error)
        time.sleep(delay)


class TokenBudget:
    """Record token usage for each memory-construction API call."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()

    def _ledger(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"total_tokens": 0, "calls": []}
        ledger = read_json(self.path)
        if not isinstance(ledger, dict):
            raise RuntimeError("token usage ledger must be a JSON object")
        ledger.pop("hard_limit", None)
        ledger.pop("stop_limit", None)
        ledger.setdefault("total_tokens", 0)
        ledger.setdefault("calls", [])
        if not isinstance(ledger["calls"], list):
            raise RuntimeError("token usage ledger calls must be an array")
        return ledger

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return int(self._ledger()["total_tokens"])

    def record(
        self,
        *,
        stage: str,
        model: str,
        usage: dict[str, Any],
        response_id: str | None,
    ) -> None:
        with self._lock:
            ledger = self._ledger()
            total = int(
                usage.get(
                    "total_tokens",
                    int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0)),
                )
            )
            ledger["calls"].append(
                {
                    "at": datetime.now(UTC).isoformat(),
                    "stage": stage,
                    "model": model,
                    "response_id": response_id,
                    "input_tokens": int(usage.get("input_tokens", 0)),
                    "output_tokens": int(usage.get("output_tokens", 0)),
                    "total_tokens": total,
                }
            )
            ledger["total_tokens"] = int(ledger["total_tokens"]) + total
            write_json(self.path, ledger)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return self._ledger()


class ResponsesApiError(RuntimeError):
    pass


class ResponsesRequestError(ResponsesApiError):
    """A request failed permanently or exhausted the API client's retries."""


class InvalidStructuredOutputError(ResponsesApiError):
    """The provider returned text that could not be parsed as JSON."""

    def __init__(self, message: str, *, raw_text: str) -> None:
        super().__init__(message)
        self.raw_text = raw_text


def _output_text(response: dict[str, Any]) -> str:
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                return content["text"]
    if isinstance(response.get("output_text"), str):
        return response["output_text"]
    raise ResponsesApiError("Responses API result contains no output_text")


def _chat_output_text(response: dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ResponsesApiError(
            "Chat Completions result contains no choices[0].message.content"
        ) from exc
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text = "".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}
        )
        if text:
            return text
    raise ResponsesApiError("Chat Completions message content is not text")


def _normalized_usage(response: dict[str, Any]) -> dict[str, Any]:
    usage = dict(response.get("usage") or {})
    if "input_tokens" not in usage and "prompt_tokens" in usage:
        usage["input_tokens"] = usage["prompt_tokens"]
    if "output_tokens" not in usage and "completion_tokens" in usage:
        usage["output_tokens"] = usage["completion_tokens"]
    return usage


def _parse_structured_json(raw_text: str) -> Any:
    """Parse JSON while removing only an unambiguous fence or text prefix."""
    text = raw_text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as initial_error:
        last_error = initial_error
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].strip().startswith("```") and lines[-1].strip() == "```":
            try:
                return json.loads("\n".join(lines[1:-1]).strip())
            except json.JSONDecodeError as exc:
                last_error = exc

        decoder = json.JSONDecoder()
        offsets = [offset for char in "[{" if (offset := text.find(char)) >= 0]
        if offsets:
            offset = min(offsets)
            try:
                result, end = decoder.raw_decode(text[offset:])
            except json.JSONDecodeError as exc:
                last_error = exc
            else:
                suffix = text[offset + end :].strip()
                if not suffix or suffix == "```":
                    return result
        raise last_error


class ResponsesJsonClient:
    """Structured JSON client targeting Chat Completions or Responses API."""

    def __init__(
        self,
        budget: TokenBudget,
        *,
        base_url: str | None = None,
        api_mode: str = "chat_completions",
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        timeout_seconds: int = 900,
        max_attempts: int = 4,
    ) -> None:
        self.budget = budget
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or DEFAULT_API_BASE_URL).rstrip(
            "/"
        )
        if api_mode not in {"responses", "chat_completions"}:
            raise ValueError("api_mode must be 'responses' or 'chat_completions'")
        self.api_mode = api_mode
        allowed_efforts = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
        if reasoning_effort is not None and reasoning_effort not in allowed_efforts:
            raise ValueError(f"unsupported reasoning_effort: {reasoning_effort!r}")
        self.reasoning_effort = reasoning_effort
        if temperature is not None and not 0 <= float(temperature) <= 2:
            raise ValueError("temperature must be between 0 and 2")
        self.temperature = None if temperature is None else float(temperature)
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        endpoint = "/responses" if self.api_mode == "responses" else "/chat/completions"
        try:
            return post_json(
                endpoint,
                payload,
                timeout=self.timeout_seconds,
                base_url=self.base_url,
                max_attempts=self.max_attempts,
            )
        except RuntimeError as exc:
            raise ResponsesRequestError(f"OpenAI-compatible {exc}") from exc

    def generate_json(
        self,
        *,
        stage: str,
        model: str,
        instructions: str,
        input_text: str,
        schema_name: str,
        schema: dict[str, Any],
        images: list[tuple[str, bytes]] | None = None,
        content_parts: list[str | bytes] | None = None,
        image_detail: str = "high",
        repair_once: bool = True,
    ) -> dict[str, Any]:
        parts: list[str | bytes] = (
            list(content_parts) if content_parts is not None else [input_text]
        )
        if content_parts is None:
            for label, jpeg in images or []:
                parts.extend((label, jpeg))

        def image_url(jpeg: bytes) -> str:
            return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")

        if self.api_mode == "responses":
            content: list[dict[str, Any]] = [
                {"type": "input_image", "image_url": image_url(part), "detail": image_detail}
                if isinstance(part, bytes)
                else {"type": "input_text", "text": part}
                for part in parts
            ]
            payload: dict[str, Any] = {
                "model": model,
                "store": False,
                "instructions": instructions,
                "input": [{"role": "user", "content": content}],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    }
                },
            }
        else:
            chat_content: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": image_url(part), "detail": image_detail}}
                if isinstance(part, bytes)
                else {"type": "text", "text": part}
                for part in parts
            ]
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": chat_content},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    },
                },
            }
            if self.reasoning_effort is not None:
                payload["reasoning_effort"] = self.reasoning_effort
            if self.temperature is not None:
                payload["temperature"] = self.temperature
        response = self._post(payload)
        usage = _normalized_usage(response)
        self.budget.record(
            stage=stage,
            model=model,
            usage=usage,
            response_id=response.get("id"),
        )
        raw_text = (
            _output_text(response) if self.api_mode == "responses" else _chat_output_text(response)
        )
        try:
            result = _parse_structured_json(raw_text)
        except json.JSONDecodeError as exc:
            if not repair_once:
                raise InvalidStructuredOutputError(
                    f"invalid structured output: {exc}", raw_text=raw_text
                ) from exc
            result = self.generate_json(
                stage=f"{stage}_repair",
                model=model,
                instructions=REPAIR_PROMPT,
                input_text=f"Invalid output:\n{raw_text}\n\nParser error: {exc}",
                schema_name=schema_name,
                schema=schema,
                images=None,
                repair_once=False,
            )
        return result
