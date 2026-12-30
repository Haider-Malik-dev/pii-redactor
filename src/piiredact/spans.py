"""Entity labels and the character span every detector returns."""

from __future__ import annotations

from dataclasses import dataclass

# Order is used for report rows; it has no effect on detection.
LABELS: tuple[str, ...] = (
    "PERSON",
    "ADDRESS",
    "EMAIL",
    "PHONE",
    "CARD",
    "IBAN",
    "SSN",
    "CNIC",
    "POLICY",
    "CLAIM",
    "DOB",
)


@dataclass(frozen=True, order=True)
class Span:
    """A half-open character range `[start, end)` in some text, with a label."""

    start: int
    end: int
    label: str
    source: str = "regex"

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError(f"bad span bounds: {self.start}..{self.end}")

    def __len__(self) -> int:
        return self.end - self.start

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end

    def text(self, doc: str) -> str:
        return doc[self.start : self.end]


# When two detections overlap, the higher number wins. Checksummed and
# strongly formatted identifiers beat context-dependent ones, and everything
# beats the statistical NER labels.
PRIORITY: dict[str, int] = {
    "EMAIL": 100,
    "IBAN": 95,
    "CARD": 90,
    "SSN": 85,
    "CNIC": 85,
    "POLICY": 80,
    "CLAIM": 80,
    "DOB": 70,
    "PHONE": 60,
    "ADDRESS": 40,
    "PERSON": 30,
}


def resolve_overlaps(spans: list[Span], text: str) -> list[Span]:
    """Keep a non-overlapping subset: higher priority first, then longer, then earlier.

    An address can run over a phone or policy number. The number wins, and the rest of
    the address is kept as separate spans instead of being left in the text.
    """
    ranked = sorted(spans, key=lambda s: (-PRIORITY.get(s.label, 0), -len(s), s.start))
    kept: list[Span] = []
    for span in ranked:
        inside = sorted(k for k in kept if span.overlaps(k))
        if not inside:
            kept.append(span)
        elif span.label == "ADDRESS" and all(k.label != "ADDRESS" for k in inside):
            kept.extend(_around(span, inside, text))
    return sorted(kept)


def _around(span: Span, inside: list[Span], text: str) -> list[Span]:
    """The parts of `span` between the spans `inside` it, without the punctuation at their ends."""
    parts = []
    starts = [span.start, *(k.end for k in inside)]
    ends = [*(k.start for k in inside), span.end]
    for start, end in zip(starts, ends, strict=True):
        while start < end and not text[start].isalnum():
            start += 1
        while start < end and not text[end - 1].isalnum():
            end -= 1
        if start < end:
            parts.append(Span(start, end, span.label, span.source))
    return parts
