"""Optional spaCy layer for person names and street addresses.

Names: en_core_web_sm's PERSON entities, cleaned up. A span followed by a
colon ("Handler:") or that is a form word ("Madam", "Mobile") is dropped;
leading honorifics and greetings ("Mr", "Hello") and trailing possessives are
trimmed; a span on a line labelled "Vehicle:" or "Address:" is dropped. A
name after a title ("Ms Ayesha Khan") or a name field label ("Name:",
"Policyholder:") is added even if the model missed it.

Addresses: the model has no address label, so they are built in two steps.
A spaCy `Matcher` finds where an address starts: a house number, capitalised
words and a street word ("14 Quillwood Avenue"), or "House/Flat/Plot (No.)
12". The span is then extended over the parts that follow, after a comma or
alone on the next line: parts spaCy tags as a place (GPE, LOC, FAC), parts containing a UK postcode,
a US state and ZIP, a sector code like F-7/2 or a word such as Street, Block,
Phase or Town, and one capitalised town name directly after such a part.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator
from typing import Any

from piiredact.spans import Span

log = logging.getLogger(__name__)

DEFAULT_MODEL = "en_core_web_sm"

STREET_WORDS = [
    "road", "rd", "street", "st", "lane", "ln", "close", "avenue", "ave", "grove", "crescent",
    "drive", "dr", "way", "gardens", "court", "ct", "boulevard", "blvd", "place", "pl",
    "terrace", "square", "mews", "row", "parade", "walk",
]  # fmt: skip
UNIT_WORDS = ["house", "flat", "plot", "apartment", "apt", "unit", "suite"]
AREA_WORDS = {
    "street", "lane", "road", "block", "sector", "phase", "town", "colony", "society",
    "avenue", "gardens", "estate", "scheme", "nagar", "mohalla",
}  # fmt: skip
PLACE_LABELS = {"GPE", "LOC", "FAC"}
# Pipeline parts the layer doesn't use; leaving them out roughly halves the time per document.
UNUSED_PIPES = ["parser", "lemmatizer", "tagger", "attribute_ruler"]

# Words the small model tags as PERSON in form-like text.
FORM_WORDS = {
    "address", "applicant", "claimant", "claims", "contact", "date", "dob", "d.o.b", "email",
    "handler", "insured", "madam", "mobile", "name", "notes", "phone", "policy",
    "policyholder", "sir", "subject", "team", "tel", "witness",
}  # fmt: skip
_NAME_FIELD = re.compile(
    r"^[ \t]*(?:name|full name|applicant|policyholder|insured|claimant|handler)[ \t]*:[ \t]*"
    r"([A-Z][\w'\u2019-]*(?:[ \t]+[A-Z][\w'\u2019-]*){0,3})[ \t]*$",
    re.I | re.M,
)
_OTHER_FIELD = re.compile(
    r"^[ \t]*(?:vehicle|address|e-?mail|phone|mobile|tel|policy|claim|dob|d\.o\.b\.?"
    r"|date of birth|contact(?: number)?|subject|cnic|ssn|social security number)[ \t]*:",
    re.I,
)
_LEADING = re.compile(
    r"(?:(?:Mr|Mrs|Ms|Miss|Mx|Dr|Sir|Madam|Prof|Hello|Hi|Dear|Witness|Insured|Handler"
    r"|Policyholder|Claimant)\.?\s+)+"
)
_TRAILING = re.compile(r"(?:['\u2019]s?)?[\s,.;:!?]*$")  # 's, curly 's, trailing punctuation
# Ahmed, O'Brien, McDonald, Smith-Jones
_NAME_WORD = r"(?:[A-Z]['\u2019])?[A-Z][a-z]+(?:[A-Z][a-z]+)?(?:-[A-Z][a-z]+)?"
_TITLED_NAME = re.compile(
    rf"\b(?:Mr|Mrs|Ms|Miss|Mx|Dr)\.?[ \t]+({_NAME_WORD}(?:[ \t]+{_NAME_WORD}){{0,2}})\b"
)

# The next part of an address: after a comma, or alone on the next line
# (letter-style signature blocks). `eol` is set when the part ends its line.
_SEGMENT = re.compile(
    r"(?P<sep>,[ \t]*|[ \t]*\n[ \t]*)"
    r"(?P<part>[A-Z0-9][\w/&'-]*(?:[ \t]+[A-Z0-9][\w/&'-]*){0,4})"
    r"(?P<eol>(?=[ \t]*(?:[\n,]|$)))?"
)
SIGN_OFFS = {"thanks", "regards", "best", "cheers", "sincerely", "yours", "kind regards"}
_TOWN = re.compile(r"[A-Z][a-z]+(?:[ -][A-Z][a-z]+){0,2}")
_UK_POSTCODE = re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s+\d[A-Z]{2}\b")
_US_STATE_ZIP = re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
_PK_SECTOR = re.compile(r"\b[A-Z]-\d{1,2}(?:/\d)?\b")
_ROMAN_TAIL = re.compile(r"\b[IVX]{1,4}$")
_UNIT_PREFIX = re.compile(r"(?:Flat|Apt\.?|Apartment|Unit|Suite)[ \t]+\w+(?:,[ \t]*|[ \t]*\n)$")
_HOUSE_SUFFIX = re.compile(r"-[A-Za-z]\b")


class NerUnavailable(RuntimeError):
    """spaCy or its model isn't installed."""


class SpacyDetector:
    labels = ("PERSON", "ADDRESS")

    def __init__(self, model: str = DEFAULT_MODEL, nlp: Any = None):
        try:
            import spacy
            from spacy.matcher import Matcher
        except ModuleNotFoundError as exc:
            raise NerUnavailable(
                "spaCy is not installed. Install the extra: pip install 'pii-redactor[ner]'"
            ) from exc
        except ImportError as exc:  # installed but broken, e.g. a native library won't load
            raise NerUnavailable(f"spaCy could not be imported: {exc}") from exc
        if nlp is None:
            try:
                nlp = spacy.load(model, exclude=UNUSED_PIPES)
            except OSError as exc:
                raise NerUnavailable(
                    f"spaCy model {model!r} is not installed. Run: python -m spacy download {model}"
                ) from exc
        self.nlp = nlp
        self.model = f"{nlp.meta.get('lang', '')}_{nlp.meta.get('name', '')}"
        self.version = nlp.meta.get("version", "")
        self.matcher = Matcher(nlp.vocab)
        number = {"TEXT": {"REGEX": r"^\d{1,5}[A-Za-z]?$"}}
        self.matcher.add(
            "STREET",
            [[number, {"IS_TITLE": True, "OP": "+"}, {"LOWER": {"IN": STREET_WORDS}}]],
        )
        self.matcher.add(
            "UNIT",
            [
                [
                    {"LOWER": {"IN": UNIT_WORDS}},
                    {"LOWER": {"IN": ["no", "no.", "#"]}, "OP": "?"},
                    {"ORTH": ".", "OP": "?"},
                    number,
                ]
            ],
        )

    def detect(self, text: str) -> list[Span]:
        return self._spans(self.nlp(text))

    def detect_many(self, texts: Iterable[str], batch_size: int = 32) -> Iterator[list[Span]]:
        for doc in self.nlp.pipe(texts, batch_size=batch_size):
            yield self._spans(doc)

    def _spans(self, doc: Any) -> list[Span]:
        text = doc.text
        places = [(e.start_char, e.end_char) for e in doc.ents if e.label_ in PLACE_LABELS]
        spans: list[Span] = []
        for _, first, last in self.matcher(doc):
            if last - first > 6:  # number + at most four words + street word
                continue
            start = doc[first].idx
            end = doc[last - 1].idx + len(doc[last - 1])
            suffix = _HOUSE_SUFFIX.match(text, end)  # "69-B" is split into three tokens
            if suffix:
                end = suffix.end()
            prefix = _UNIT_PREFIX.search(text, max(0, start - 30), start)
            if prefix and prefix.end() == start:
                start = prefix.start()
            spans.append(Span(start, _extend_address(text, end, places), "ADDRESS", "ner"))
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                spans.extend(_person_spans(text, ent.start_char, ent.end_char))
        for m in _NAME_FIELD.finditer(text):
            spans.append(Span(m.start(1), m.end(1), "PERSON", "ner"))
        for m in _TITLED_NAME.finditer(text):  # "Ms Ayesha Khan", which the model can miss
            if m.group(1).lower() not in FORM_WORDS:
                spans.append(Span(m.start(1), m.end(1), "PERSON", "ner"))
        return spans


def _addressy(text: str, start: int, end: int, places: list[tuple[int, int]]) -> bool:
    part = text[start:end]
    if any(s < end and start < e for s, e in places):
        return True
    if any(word.lower() in AREA_WORDS for word in part.split()):
        return True
    patterns = (_UK_POSTCODE, _US_STATE_ZIP, _PK_SECTOR, _ROMAN_TAIL)
    return any(p.search(part) for p in patterns)


def _extend_address(text: str, end: int, places: list[tuple[int, int]]) -> int:
    """Move `end` over the following parts that belong to the address."""
    best, pos, previous_ok, town_used = end, end, True, False
    for _ in range(5):
        m = _SEGMENT.match(text, pos)
        if not m:
            break
        part = m.group("part")
        if "\n" in m.group("sep") and (m.group("eol") is None or part.lower() in SIGN_OFFS):
            break  # a new line continues the address only if the whole line is a part
        if _addressy(text, m.start("part"), m.end("part"), places):
            best, previous_ok = m.end(), True
        elif previous_ok and not town_used and _TOWN.fullmatch(part):
            # "..., Satellite Town, Rawalpindi": the model doesn't always tag
            # the town as a place, so allow one plain capitalised name.
            best, town_used = m.end(), True
        else:
            previous_ok = False
        pos = m.end()
    return best


def _person_spans(text: str, start: int, end: int) -> list[Span]:
    spans = []
    # A name never runs over a line break; signature blocks put one item per line.
    for line in re.finditer(r"[^\n]+", text[start:end]):
        s, e = start + line.start(), start + line.end()
        leading = _LEADING.match(text, s, e)
        if leading:
            s = leading.end()
        trailing = _TRAILING.search(text, s, e)
        if trailing:
            e = trailing.start()
        name = text[s:e]
        if not name or not name[0].isupper() or any(c.isdigit() or c == "@" for c in name):
            continue
        if name.lower() in FORM_WORDS or text[e : e + 2].lstrip().startswith(":"):
            continue  # "Madam", "Handler: ..."
        line_start = text.rfind("\n", 0, s) + 1
        if _OTHER_FIELD.match(text[line_start:s]):
            continue  # "Vehicle: Hyundai Tucson"
        spans.append(Span(s, e, "PERSON", "ner"))
    return spans


def load_ner(mode: str = "auto", model: str = DEFAULT_MODEL) -> SpacyDetector | None:
    """`off`: no NER. `on`: NER or an error. `auto`: NER if spaCy and the model are installed."""
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"NER mode must be auto, on or off, not {mode!r}")
    if mode == "off":
        return None
    try:
        return SpacyDetector(model)
    except NerUnavailable as exc:
        if mode == "on":
            raise
        log.warning("Names and addresses will not be redacted: %s", exc)
        return None
