"""A thin wrapper around `client.messages.create` that never sends the original values.

Redact the system prompt and every text block with one per-request vault,
call the Messages API, then restore the reply. This is the only module that
imports the Anthropic SDK.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import anthropic

from piiredact.redactor import OnUnknown, Redactor, restore
from piiredact.vault import Vault

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
MAX_TOKENS = 16_000

PLACEHOLDER_NOTE = (
    "Some personal details in this conversation were replaced with placeholders in square "
    "brackets, such as [PERSON_1] or [EMAIL_2]. When you need one of those values, write its "
    "placeholder exactly as it appears. Do not invent new placeholders."
)


class LLMError(RuntimeError):
    """A model call failed in a way the user should see as a message, not a traceback."""


class RefusalError(LLMError):
    pass


class UnsupportedContentError(ValueError):
    """A content block the wrapper can't redact (images, documents, tool calls...)."""


@dataclass
class RedactedReply:
    text: str  # the model's reply with original values restored
    model_text: str  # the reply as the model wrote it, with placeholders
    stop_reason: str | None
    unknown: list[str]  # placeholders in the reply that this request never issued
    missing: list[str]  # placeholders that were sent but didn't come back
    vault: Vault
    request: dict[str, Any]  # exactly what was passed to messages.create
    response: Any


class RedactingClient:
    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        redactor: Redactor | None = None,
        model: str | None = None,
        max_tokens: int = MAX_TOKENS,
        placeholder_note: bool = True,
        on_unknown: OnUnknown = "keep",
    ):
        if client is None:
            client = anthropic.Anthropic()
            # The SDK only notices missing credentials once a request is made.
            if not (client.api_key or client.auth_token):
                raise LLMError(
                    "No Anthropic credentials found. Set ANTHROPIC_API_KEY (see .env.example)."
                )
        self._client = client
        self.redactor = redactor or Redactor()
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
        self.max_tokens = max_tokens
        self.placeholder_note = placeholder_note
        self.on_unknown = on_unknown

    def create(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: str | list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> RedactedReply:
        """Redact, call `messages.create`, restore. Extra kwargs go to the SDK unchanged."""
        vault = Vault()
        # Reserve placeholder-shaped text across the whole request before any
        # placeholder is issued, so numbering can't collide with it.
        for text in _texts(system, messages):
            vault.reserve_in(text)

        def redact(text: str) -> str:
            return self.redactor.redact(text, vault).text

        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{**m, "content": _map_content(m["content"], redact)} for m in messages],
            **kwargs,
        }
        safe_system = _map_system(system, redact)
        if self.placeholder_note and len(vault):
            safe_system = _append_note(safe_system)
        if safe_system:
            request["system"] = safe_system

        try:
            response = self._client.messages.create(**request)
        # The SDK has already retried connection errors, 429s and 5xx by now.
        except anthropic.AuthenticationError as exc:
            raise LLMError("The Anthropic API rejected the credentials.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Rate limited by the Anthropic API. Try again shortly.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API.") from exc

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            reason = details and (details.explanation or details.category)
            raise RefusalError(f"The model declined to answer: {reason or 'no reason given'}")

        # Thinking blocks come before the text, so pick text blocks by type.
        model_text = "".join(b.text for b in response.content if b.type == "text")
        restored = restore(model_text, vault, on_unknown=self.on_unknown)
        if restored.unknown:
            log.warning("Reply used placeholders that were never issued: %s", restored.unknown)
        return RedactedReply(
            text=restored.text,
            model_text=model_text,
            stop_reason=response.stop_reason,
            unknown=restored.unknown,
            missing=restored.missing,
            vault=vault,
            request=request,
            response=response,
        )


def _block_type(block: Any) -> str | None:
    return block.get("type") if isinstance(block, dict) else None


def _map_content(content: Any, redact: Callable[[str], str]) -> Any:
    if isinstance(content, str):
        return redact(content)
    blocks = []
    for block in content:
        kind = _block_type(block)
        if kind == "text":
            blocks.append({**block, "text": redact(block["text"])})
        elif kind == "tool_result" and "content" in block:
            blocks.append({**block, "content": _map_content(block["content"], redact)})
        else:
            raise UnsupportedContentError(
                f"Can't redact a {kind or type(block).__name__!r} block; only plain strings, "
                "text blocks and tool_result blocks with text are supported."
            )
    return blocks


def _map_system(system: str | list[dict[str, Any]] | None, redact: Callable[[str], str]) -> Any:
    if system is None:
        return None
    return _map_content(system, redact)


def _append_note(system: Any) -> Any:
    if not system:
        return PLACEHOLDER_NOTE
    if isinstance(system, str):
        return f"{system}\n\n{PLACEHOLDER_NOTE}"
    return [*system, {"type": "text", "text": PLACEHOLDER_NOTE}]


def _texts(system: Any, messages: Sequence[dict[str, Any]]) -> Iterator[str]:
    """Every string the request will redact, without changing anything."""
    found: list[str] = []

    def collect(text: str) -> str:
        found.append(text)
        return text

    try:
        if system is not None:
            _map_content(system, collect)
        for m in messages:
            _map_content(m["content"], collect)
    except UnsupportedContentError:
        pass  # create() hits the same block next and raises with the full message
    return iter(found)
