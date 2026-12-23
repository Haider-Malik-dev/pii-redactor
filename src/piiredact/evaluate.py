"""Precision, recall and F1 per entity type against gold spans."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from piiredact.corpus import TRAP_KINDS, Document, is_common_word_name
from piiredact.redactor import Redactor, restore
from piiredact.spans import LABELS, Span

Match = Literal["exact", "overlap"]


@dataclass
class Counts:
    gold: int = 0
    pred: int = 0
    tp: int = 0

    @property
    def precision(self) -> float | None:
        return self.tp / self.pred if self.pred else None

    @property
    def recall(self) -> float | None:
        return self.tp / self.gold if self.gold else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None:
            return None
        return 2 * p * r / (p + r) if p + r else 0.0


@dataclass
class LayerResult:
    name: str
    per_label: dict[str, Counts]
    overall: Counts
    ms_per_doc: float
    trap_hits: Counter = field(default_factory=Counter)
    trap_totals: Counter = field(default_factory=Counter)
    word_names: Counts = field(default_factory=Counts)
    round_trip_ok: int = 0
    docs: int = 0


def _true_positives(gold: list[Span], pred: list[Span], match: Match) -> list[tuple[Span, Span]]:
    """One-to-one pairs of (gold, predicted) spans with the same label."""
    if match == "exact":
        index = {(p.start, p.end, p.label): p for p in pred}
        return [
            (g, index[(g.start, g.end, g.label)])
            for g in gold
            if (g.start, g.end, g.label) in index
        ]
    pairs, used = [], set()
    for g in sorted(gold):
        for i, p in enumerate(pred):
            if i not in used and p.label == g.label and p.overlaps(g):
                pairs.append((g, p))
                used.add(i)
                break
    return pairs


def score_layer(
    name: str,
    docs: Sequence[Document],
    predictions: Sequence[list[Span]],
    elapsed: float = 0.0,
    match: Match = "exact",
) -> LayerResult:
    per_label = {label: Counts() for label in LABELS}
    result = LayerResult(name, per_label, Counts(), 1000 * elapsed / max(len(docs), 1))
    for doc, pred in zip(docs, predictions, strict=True):
        pairs = _true_positives(doc.entities, pred, match)
        for g in doc.entities:
            per_label[g.label].gold += 1
        for p in pred:
            per_label[p.label].pred += 1
        for g, _ in pairs:
            per_label[g.label].tp += 1
        # Names that are also ordinary words (Will Baker, Rose Khan): recall only.
        found = {id(g) for g, _ in pairs}
        for g in doc.entities:
            if g.label == "PERSON" and is_common_word_name(g.text(doc.text)):
                result.word_names.gold += 1
                result.word_names.tp += id(g) in found
        # Hard cases that must be left alone: any overlapping redaction is a hit.
        for trap in doc.traps:
            result.trap_totals[trap.label] += 1
            result.trap_hits[trap.label] += any(p.overlaps(trap) for p in pred)
    for c in per_label.values():
        result.overall.gold += c.gold
        result.overall.pred += c.pred
        result.overall.tp += c.tp
    return result


def evaluate(
    name: str, docs: Sequence[Document], redactor: Redactor, match: Match = "exact"
) -> LayerResult:
    """Detect on every document, score, and check that restore(redact(x)) == x."""
    texts = [d.text for d in docs]
    started = time.perf_counter()
    predictions = redactor.detect_many(texts)
    elapsed = time.perf_counter() - started
    result = score_layer(name, docs, predictions, elapsed, match)
    result.docs = len(docs)
    for text, spans in zip(texts, predictions, strict=True):
        redacted = redactor.redact(text, spans=spans)
        result.round_trip_ok += restore(redacted.text, redacted.vault).text == text
    return result


def _fmt(value: float | None) -> str:
    return "    -" if value is None else f"{value:.3f}"


def format_layer(result: LayerResult) -> str:
    lines = [
        f"{result.name}  ({result.ms_per_doc:.1f} ms per document)",
        f"{'type':<9} {'gold':>5} {'pred':>5} {'tp':>5}  {'precision':>9} {'recall':>6} {'f1':>6}",
    ]
    rows = [(label, c) for label, c in result.per_label.items() if c.gold or c.pred]
    rows.append(("overall", result.overall))
    for label, c in rows:
        lines.append(
            f"{label:<9} {c.gold:>5} {c.pred:>5} {c.tp:>5}  {_fmt(c.precision):>9} "
            f"{_fmt(c.recall):>6} {_fmt(c.f1):>6}"
        )
    wn = result.word_names
    lines.append("hard cases")
    lines.append(f"  {'names that are also words (Will Baker), found':<50} {wn.tp:>4} / {wn.gold}")
    lines.append("  should be left alone, but redacted:")
    for kind, description in TRAP_KINDS.items():
        if result.trap_totals[kind]:
            hits, total = result.trap_hits[kind], result.trap_totals[kind]
            lines.append(f"    {description:<48} {hits:>4} / {total}")
    if result.docs:
        lines.append(
            f"round trip: {result.round_trip_ok} / {result.docs} documents restored exactly"
        )
    return "\n".join(lines)


def corpus_summary(docs: Sequence[Document]) -> str:
    kinds = Counter(d.kind for d in docs)
    regions = Counter(d.region for d in docs)
    entities = sum(len(d.entities) for d in docs)
    traps = sum(len(d.traps) for d in docs)
    kind_text = ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))
    region_text = ", ".join(f"{n} {r}" for r, n in sorted(regions.items()))
    return (
        f"{len(docs)} documents ({kind_text}; {region_text})\n"
        f"{entities} gold entities, {traps} hard-case traps"
    )
