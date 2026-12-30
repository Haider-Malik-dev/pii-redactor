"""Detect, replace with placeholders, and restore."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from piiredact.config import DetectorConfig, Settings
from piiredact.detectors import RegexLayer, find_repeats
from piiredact.ner import load_ner
from piiredact.spans import Span, resolve_overlaps
from piiredact.vault import PLACEHOLDER_LIKE, Vault, canonical

OnUnknown = Literal["keep", "remove", "raise"]


class Detector(Protocol):
    def detect(self, text: str) -> list[Span]: ...


class UnknownPlaceholderError(ValueError):
    """The model wrote a placeholder that this request never handed out."""


@dataclass(frozen=True)
class Entity:
    label: str
    start: int  # offsets into the original text
    end: int
    placeholder: str


@dataclass
class Redaction:
    text: str
    vault: Vault
    entities: list[Entity]


@dataclass
class Restoration:
    text: str
    # Placeholder-shaped strings with no entry in the vault: the model made
    # them up, or they were already in the input. Canonical form, first-seen order.
    unknown: list[str]
    # Placeholders in the vault that never came back. Often fine (the model
    # didn't need that value), but worth surfacing for templated replies.
    missing: list[str]


class Redactor:
    """Regex layer plus an optional NER layer, merged by `resolve_overlaps`."""

    def __init__(self, config: DetectorConfig | None = None, ner: Detector | None = None):
        self.regex = RegexLayer(config)
        self.ner = ner

    @classmethod
    def from_settings(cls, settings: Settings, ner_mode: str | None = None) -> Redactor:
        """Build from environment settings; `ner_mode` overrides `settings.ner`."""
        ner = load_ner(ner_mode or settings.ner, settings.spacy_model)
        return cls(settings.detector_config(), ner)

    def detect(self, text: str) -> list[Span]:
        text = _plain_line_ends(text)
        spans = self.regex.detect(text)
        if self.ner is not None:
            spans.extend(self.ner.detect(text))
        return resolve_overlaps(spans, text)

    def detect_many(self, texts: Sequence[str]) -> list[list[Span]]:
        """`detect` for a batch; lets the NER layer batch its own work."""
        texts = [_plain_line_ends(t) for t in texts]
        found = [self.regex.detect(t) for t in texts]
        if self.ner is not None:
            batch = getattr(self.ner, "detect_many", None)
            ner = list(batch(texts)) if batch else [self.ner.detect(t) for t in texts]
            found = [r + n for r, n in zip(found, ner, strict=True)]
        return [resolve_overlaps(spans, text) for spans, text in zip(found, texts, strict=True)]

    def redact(
        self, text: str, vault: Vault | None = None, spans: list[Span] | None = None
    ) -> Redaction:
        """Replace every detected value with its placeholder.

        Pass the same `vault` for every message of one request so a value gets
        the same placeholder everywhere. If you do, call `vault.reserve_in()` on
        all the texts first (the Anthropic wrapper does this). `spans` skips
        detection and uses spans you already have (non-overlapping, sorted).
        """
        vault = Vault() if vault is None else vault
        vault.reserve_in(text)
        if spans is None:
            spans = self.detect(text)
            # A number the vault has from an earlier text counts here without its context.
            if known := find_repeats(text, vault.labelled_values()):
                spans = resolve_overlaps([*spans, *known], text)
        out: list[str] = []
        entities: list[Entity] = []
        cursor = 0
        for span in spans:
            placeholder = vault.placeholder_for(span.label, span.text(text))
            out.append(text[cursor : span.start])
            out.append(placeholder)
            entities.append(Entity(span.label, span.start, span.end, placeholder))
            cursor = span.end
        out.append(text[cursor:])
        return Redaction("".join(out), vault, entities)


def _plain_line_ends(text: str) -> str:
    """Windows line ends as a space and a newline, which leaves every offset where it was."""
    return text.replace("\r\n", " \n")


def restore(text: str, vault: Vault, on_unknown: OnUnknown = "keep") -> Restoration:
    """Put original values back in place of placeholders.

    Accepts the variants in `PLACEHOLDER_LIKE`. A bracketed placeholder the
    vault doesn't know is kept (default), removed, or raises; a bare
    `LABEL_N` without brackets is only replaced when the vault knows it,
    since it might be ordinary text.
    """
    unknown: list[str] = []
    seen: set[str] = set()

    def substitute(m: re.Match[str]) -> str:
        placeholder = canonical(m)
        if placeholder is None:
            return m.group(0)
        value = vault.value_of(placeholder)
        if value is not None:
            seen.add(placeholder)
            return value
        if m.group("bare_label"):
            return m.group(0)
        if placeholder not in unknown:
            unknown.append(placeholder)
        if on_unknown == "raise":
            raise UnknownPlaceholderError(f"{placeholder} is not in this request's vault")
        return "" if on_unknown == "remove" else m.group(0)

    # One pass, so a restored value is never itself scanned for placeholders.
    restored = PLACEHOLDER_LIKE.sub(substitute, text)
    missing = [p for p in vault.placeholders() if p not in seen]
    return Restoration(restored, unknown, missing)
