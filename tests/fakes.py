from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from piiredact.spans import Span


def fake_reply(
    text: str,
    stop_reason: str = "end_turn",
    stop_details: Any = None,
) -> SimpleNamespace:
    """A stand-in for a Message: an empty thinking block followed by the text."""
    return SimpleNamespace(
        model="claude-opus-5-5",
        stop_reason=stop_reason,
        stop_details=stop_details,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


class FakeAnthropic:
    """Records the kwargs of each messages.create call and returns canned replies."""

    def __init__(self, *replies: SimpleNamespace, error: Exception | None = None):
        self.calls: list[dict[str, Any]] = []
        self._replies = list(replies)
        self._error = error
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._replies.pop(0)


class FixedDetector:
    """An NER stand-in that labels fixed substrings."""

    def __init__(self, label: str, *values: str):
        self.label = label
        self.values = values

    def detect(self, text: str) -> list[Span]:
        spans = []
        for value in self.values:
            start = text.find(value)
            while start != -1:
                spans.append(Span(start, start + len(value), self.label, source="ner"))
                start = text.find(value, start + 1)
        return spans
