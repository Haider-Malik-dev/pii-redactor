"""Regex detectors for structured identifiers.

Each `find_*` function returns spans for one entity type. Where a number has a
checksum (cards, IBANs) it is checked; where it only has a structure (SSN,
CNIC, phone numbers) the structure is checked, and formats that are easy to
confuse with other numbers need a context word nearby.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import replace

from piiredact.checksums import (
    ASCII_DIGITS,
    IBAN_LENGTHS,
    INVISIBLE,
    card_network,
    cnic_valid,
    iban_valid,
    luhn_valid,
    ssn_valid,
)
from piiredact.config import DetectorConfig
from piiredact.spans import Span

# How far back (in characters, same line) to look for context words.
CUE_WINDOW = 30


def _label(words: str) -> str:
    """A pattern for `words` in any case, on their own or inside a field name.

    "phone" is found in "Phone:", "phone_number", "homePhone", "PhoneNumber" and "phone2",
    but not in "phonetics".
    """
    start = r"(?:(?<![^\W_])|(?<=[a-z])(?=[A-Z]))"
    end = r"(?:(?![^\W\d_])|(?=[A-Z][a-z]))"
    return rf"{start}(?i:{words}){end}"


def _urdu(words: str) -> str:
    """A pattern for Urdu `words`. Some keyboards type the Arabic yeh and kaf in them."""
    return rf"(?<!\w)(?:{words.replace('ی', '[یيى]').replace('ک', '[کك]')})(?!\w)"


# Digits of other alphabets are read as 0-9 so that every rule and checksum applies to them.
# Web pages, PDFs and word processors put these where a person typed a space or a hyphen.
_TYPOGRAPHIC = str.maketrans(
    {
        **ASCII_DIGITS,
        "\u00a0": " ",  # no-break space
        "\u2007": " ",  # figure space
        "\u2009": " ",  # thin space
        "\u202f": " ",  # narrow no-break space
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
    }
)
# An en dash or minus sign is a hyphen only inside a number. After a word
# ("Mobile \u2013 0301...") it is punctuation.
_DASH_IN_NUMBER = re.compile(r"(?<=\d)[\u2012\u2013\u2212](?=\d)")


def plain_characters(text: str) -> str:
    """`text` with plain spaces, hyphens and digits. Offsets stay the same."""
    return _DASH_IN_NUMBER.sub("-", text.translate(_TYPOGRAPHIC))


# --- email -------------------------------------------------------------------

_EMAIL_DOMAIN = re.compile(
    r"@(?:[^\W_](?:[\w-]*[^\W_])?\.)+(?:xn--[A-Za-z0-9-]+|[A-Za-z]{2,}|[^\W\d_]{2,})"
)
_EMAIL_MARKS = "._%+-'\u2019"  # beside letters and digits of any alphabet


def find_emails(text: str) -> list[Span]:
    spans = []
    end = 0
    for m in _EMAIL_DOMAIN.finditer(text):
        # Read the part before the @ backwards, so that none of it is left in the text.
        start = m.start()
        while start > end and _in_email_name(text[start - 1]):
            start -= 1
        # Quotes, a bullet or Markdown emphasis in front are not part of the address.
        while start < m.start() and not text[start].isalnum():
            start += 1
        if start < m.start():
            end = m.end()
            spans.append(Span(start, end, "EMAIL"))
    return spans


def _in_email_name(char: str) -> bool:
    if char.isalnum() or char in _EMAIL_MARKS:
        return True
    return unicodedata.category(char).startswith("M")  # an accent or vowel sign of its own


# --- phone numbers (Pakistan, UK, North America) -------------------------------

_PHONE_BODY = r"(?:\+|00)?\(?\d[\d ().\-]{6,20}\d(?!\w)"
_PHONE_CANDIDATE = re.compile(r"(?:(?<![\w+/-])|(?<=wa\.me/))" + _PHONE_BODY)
# "0301-0001234/0302-0001234": a slash or hyphen may join a second phone number to
# the first, though before any other number it usually means a date or a reference.
_JOINED_PHONE = re.compile(r"(?<=[/-])" + _PHONE_BODY)
_DIGIT_GROUP = re.compile(r"\d+")
_DECIMAL = re.compile(r"\+\d+\.\d+")
_PHONE_CUES = re.compile(
    _label(
        "phone|tel|telephone|mobile|mob|cell|cellphone|call|ring|whatsapp|contact|fax|landline"
        "|sms|ph"
    )
    + "|"
    + _urdu(r"(?:ٹیلی\s?)?فون|موبائی?ل|رابطہ|واٹس\s?ایپ")
)
# Words that introduce a number which is not a phone number.
_NOT_PHONE_CUES = re.compile(
    r"\b(?:ref|reference|invoice|inv|order|account|acct|a/c|receipt|transaction|txn|tracking"
    r"|serial|chassis|engine|imei|vin|ntn|sort\s+code|registration|reg)\b",
    re.I,
)
_PK_NATIONAL = re.compile(r"3[0-4]\d{8}|(?:21|42)\d{8}|(?:22|41|51|52|61|81|91)\d{7}")
# The landlines of all other areas: 055-3001234, 0992-300123.
_PK_LANDLINE = re.compile(r"[24-9]\d{8}")
_UK_NATIONAL = re.compile(r"[1237]\d{9}|1\d{8}")
_NANP = re.compile(r"[2-9]\d{2}[2-9]\d{6}")
# "923001234567", as WhatsApp and exported contact lists write a mobile: no plus sign.
_MOBILE_WITHOUT_PLUS = re.compile(r"923[0-4]\d{8}|447[1-9]\d{8}")

# How many digits follow the country code, for the countries most likely to show up. A number
# from anywhere else may have 7 to 12, so a figure right after it can be taken along.
_NATIONAL_LENGTHS: dict[str, tuple[int, ...]] = {
    "7": (10,), "20": (8, 9, 10), "27": (9,), "30": (10,), "31": (9,), "32": (8, 9), "33": (9,),
    "34": (9,), "39": (8, 9, 10, 11), "41": (9,), "45": (8,), "46": (7, 8, 9), "47": (8,),
    "48": (9,), "60": (8, 9, 10), "61": (9,), "64": (8, 9, 10), "65": (8,), "81": (9, 10),
    "86": (10, 11), "90": (10,), "91": (10,), "93": (9,), "94": (9,), "98": (10,), "351": (9,),
    "353": (7, 8, 9), "880": (8, 9, 10), "965": (8,), "966": (8, 9), "968": (8,), "971": (8, 9),
    "973": (8,), "974": (7, 8), "977": (8, 9, 10),
}  # fmt: skip
_OTHER_LENGTHS = tuple(range(7, 13))
# Every country code in use, without 1, 44 and 92, whose formats are above.
_COUNTRY_CODE = re.compile(
    r"7|2[07]|3[0-469]|4[013-9]|5[1-8]|6[0-6]|8[1246]|9[0-58]"
    r"|21[12368]|2[2-4]\d|25[0-8]|26\d|29[01789]|35\d|37[0-8]|38[0-35-79]|42[013]|50\d|59\d"
    r"|67[02-9]|68[0-35-9]|69[0-2]|85[02356]|88[06]|96[0-8]|97[0-7]|99[2-68]"
)


def _visible(text: str) -> tuple[str, Sequence[int]]:
    """`text` without the characters that are drawn as nothing, and where the others stood."""
    if not INVISIBLE.search(text):
        return text, range(len(text))
    kept = [i for i, char in enumerate(text) if not INVISIBLE.match(char)]
    return "".join(text[i] for i in kept), kept


def _shifted(span: Span, offsets: Sequence[int]) -> Span:
    return replace(span, start=offsets[span.start], end=offsets[span.end - 1] + 1)


def _line_before(text: str, start: int, size: int = CUE_WINDOW) -> str:
    before = text[max(0, start - size) : start]
    return before.rsplit("\n", 1)[-1]


def _nearest_cue(before: str) -> str | None:
    """'phone', 'other' or None, whichever kind of cue word sits closest to the number."""
    best: tuple[int, str] | None = None
    for kind, pattern in (("phone", _PHONE_CUES), ("other", _NOT_PHONE_CUES)):
        for m in pattern.finditer(before):
            if best is None or m.end() > best[0]:
                best = (m.end(), kind)
    return best[1] if best else None


def _international_ok(digits: str) -> bool:
    if digits.startswith("1"):
        return len(digits) == 11 and bool(_NANP.fullmatch(digits[1:]))
    for code, formats in (("44", [_UK_NATIONAL]), ("92", [_PK_NATIONAL, _PK_LANDLINE])):
        if digits.startswith(code):
            rest = digits[len(code) :]
            # "+44 (0)20 ..." keeps the trunk zero in brackets.
            rest = rest[1:] if rest.startswith("0") else rest
            return any(national.fullmatch(rest) for national in formats)
    code = _COUNTRY_CODE.match(digits)
    if code is None:
        return False
    return len(digits) - code.end() in _NATIONAL_LENGTHS.get(code.group(), _OTHER_LENGTHS)


def _phone_ok(piece: str, before: str) -> bool:
    digits = "".join(_DIGIT_GROUP.findall(piece))
    if piece.startswith("+"):  # no account or order number has one
        if _DECIMAL.fullmatch(piece) or " - " in piece:  # +33.6844202 is a map position
            return False
        return _international_ok(digits)
    cue = _nearest_cue(before)
    if cue == "other":
        return False
    groups = [len(g) for g in _DIGIT_GROUP.findall(piece)]
    if piece.startswith("00"):
        # References are padded with zeros too, so other countries need a phone word.
        known = digits[2:].startswith(("1", "44", "92"))
        return (known or cue == "phone") and _international_ok(digits[2:])
    if _MOBILE_WITHOUT_PLUS.fullmatch(digits):
        return groups[0] != 4  # a reference is printed in fours
    if digits.startswith("0"):
        national = digits[1:]
        if _UK_NATIONAL.fullmatch(national) or _PK_NATIONAL.fullmatch(national):
            return True
        # Almost any ten digits fit the rest, so the area code has to stand apart, and
        # the number must not end in a pair like an IBAN printed in fours.
        apart = len(groups) > 1 and groups[0] in (3, 4) and min(groups) >= 3
        return bool(_PK_LANDLINE.fullmatch(national)) and (apart or cue == "phone")
    # No international or trunk prefix: only North American numbers qualify,
    # and only in their usual 3-3-4 grouping unless a phone word is nearby.
    if groups and groups[0] == 1 and digits.startswith("1"):
        groups, digits = groups[1:], digits[1:]
    if not _NANP.fullmatch(digits):
        return False
    return groups == [3, 3, 4] or (groups == [10] and cue == "phone")


def find_phones(text: str) -> list[Span]:
    spans = []
    m = _PHONE_CANDIDATE.search(text)
    while m:
        span = _best_phone_window(text, m.start(), m.group())
        if span:
            spans.append(span)
            # The rest of the candidate can hold another number.
            m = _JOINED_PHONE.match(text, span.end + 1) or _PHONE_CANDIDATE.search(text, span.end)
        else:
            m = _PHONE_CANDIDATE.search(text, m.end())
    return spans


def _best_phone_window(text: str, base: int, candidate: str) -> Span | None:
    """The longest run of digit groups inside `candidate` that is a valid phone number.

    The candidate regex is greedy, so "on 14 0300 1234567" arrives as one
    candidate; trying sub-windows recovers the phone number at the end.
    """
    groups = [(g.start(), g.end()) for g in _DIGIT_GROUP.finditer(candidate)]
    n = len(groups)
    for size in range(n, 0, -1):
        for i in range(n - size + 1):
            start = 0 if i == 0 else groups[i][0]
            if i > 0 and candidate[start - 1] in "(+":
                start -= 1
            end = groups[i + size - 1][1]
            piece = candidate[start:end]
            if len(piece) < 7:
                continue
            if _phone_ok(piece, _line_before(text, base + start)):
                return Span(base + start, base + end, "PHONE")
    return None


# --- payment cards -------------------------------------------------------------

# No upper limit: the run can go on into an expiry date, a CVV or an amount.
_CARD_CANDIDATE = re.compile(r"(?<![\w-])\d(?:[ .-]?\d){12,}(?![\w-])")
_MAX_CARD_GROUPS = 5
_CNIC_CUES = re.compile(
    _label(r"cnic|nicop|nic|(?:identity|id)[\s_-]*card|national[\s_-]*id(?:entity)?|nadra")
    + "|"
    + _urdu(r"شناختی\s?(?:کارڈ|نمبر)")
)
_IMEI_CUE = re.compile(r"\bimei\b", re.I)


def _card_grouping_ok(raw: str) -> bool:
    separators = set(re.findall(r"[ .-]", raw))
    if not separators:
        return True
    if len(separators) > 1:
        return False
    lengths = [len(g) for g in re.split(r"[ .-]", raw)]
    if lengths in ([4, 6, 5], [4, 6, 4]):  # Amex, Diners
        return True
    return all(n == 4 for n in lengths[:-1]) and 1 <= lengths[-1] <= 4


def _is_card(text: str, start: int, end: int) -> bool:
    raw = text[start:end]
    digits = re.sub(r"\D", "", raw)
    if card_network(digits) is None:
        return False
    if not (_card_grouping_ok(raw) and luhn_valid(digits)):
        return False
    before = _line_before(text, start)
    # IMEIs carry a Luhn digit too, and an unbroken 13-digit number after
    # "CNIC" is an identity card number.
    if _IMEI_CUE.search(before):
        return False
    return not (len(digits) == 13 and raw == digits and _CNIC_CUES.search(before))


def find_cards(text: str) -> list[Span]:
    """Card numbers, including ones with other figures beside them.

    "4111 1111 1111 1111 12/27" arrives as one run of digits, so every stretch
    of whole digit groups is tried, longest first.
    """
    spans = []
    for m in _CARD_CANDIDATE.finditer(text):
        groups = [g.span() for g in _DIGIT_GROUP.finditer(text, m.start(), m.end())]
        i = 0
        while i < len(groups):
            for j in range(min(i + _MAX_CARD_GROUPS, len(groups)), i, -1):
                start, end = groups[i][0], groups[j - 1][1]
                if _is_card(text, start, end):
                    spans.append(Span(start, end, "CARD"))
                    i = j
                    break
            else:
                i += 1
    return spans


# --- IBAN ------------------------------------------------------------------------

_IBAN_START = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2}\d{2}")
_IBAN_CHAR = re.compile(r"[ -]?([A-Za-z0-9])")


def find_ibans(text: str) -> list[Span]:
    """IBANs in either case, compact or with single spaces or hyphens.

    Each one is read up to its country's length, so an upper-case word or a second
    IBAN can follow.
    """
    spans = []
    start = _IBAN_START.search(text)
    while start:
        expected = IBAN_LENGTHS.get(start.group()[:2].upper(), 0)
        end, compact = start.end(), start.group()
        while len(compact) < expected and (char := _IBAN_CHAR.match(text, end)):
            compact += char.group(1)
            end = char.end()
        whole = len(compact) == expected and not text[end : end + 1].isalnum()
        if whole and iban_valid(compact.upper()):
            spans.append(Span(start.start(), end, "IBAN"))
        else:
            end = start.end()
        start = _IBAN_START.search(text, end)
    return spans


# --- US SSN and Pakistani CNIC -----------------------------------------------------

_SSN = re.compile(r"(?<![\w-])(\d{3})([-. ]?)(\d{2})\2(\d{4})(?![\w-])")
_SSN_CUES = re.compile(_label(r"ssn|social[\s_-]*security|ss#"))
_CNIC = re.compile(r"(?<![\w-])(\d{5})([- ]?)(\d{7})([- ]?)(\d)(?![\w-])")


def find_ssns(text: str) -> list[Span]:
    spans = []
    for m in _SSN.finditer(text):
        area, sep, group, serial = m.groups()
        if not ssn_valid(area, group, serial):
            continue
        # Dashed 3-2-4 is distinctive; any other way of writing it needs "SSN" nearby.
        if sep != "-" and not _SSN_CUES.search(_line_before(text, m.start())):
            continue
        spans.append(Span(m.start(), m.end(), "SSN"))
    return spans


def find_cnics(text: str) -> list[Span]:
    spans = []
    for m in _CNIC.finditer(text):
        first, sep, middle, sep2, last = m.groups()
        if not cnic_valid(first + middle + last):
            continue
        # Dashed 5-7-1 is distinctive; any other way of writing it needs "CNIC" nearby.
        dashed = sep == sep2 == "-"
        if not dashed and not _CNIC_CUES.search(_line_before(text, m.start())):
            continue
        spans.append(Span(m.start(), m.end(), "CNIC"))
    return spans


# --- policy and claim numbers --------------------------------------------------------


def find_patterns(text: str, patterns: Iterable[re.Pattern[str]], label: str) -> list[Span]:
    return [
        Span(m.start(), m.end(), label) for p in patterns for m in p.finditer(text) if m.group()
    ]


# --- dates of birth -------------------------------------------------------------------

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    + _urdu("جنوری|فروری|مارچ|اپریل|مئی|جون|جولائی|اگست|ستمبر|اکتوبر|نومبر|دسمبر")
    + ")"
)
_YEAR = r"(?:19|20)\d{2}"
_SHORT_YEAR = rf"(?:{_YEAR}|['\u2019]?\d{{2}})"  # 14/03/86, 14 March '86
_DATE = re.compile(
    r"(?<![\w/.-])(?:"
    rf"\d{{1,2}}[/.-]\d{{1,2}}[/.-]{_SHORT_YEAR}"
    rf"|\d{{1,2}}(?: [/.-])? \d{{1,2}}(?: [/.-])? {_YEAR}"  # 14 / 03 / 1986, 14 03 1986
    rf"|{_YEAR}(?:[/.-]| [/.-] )\d{{1,2}}(?:[/.-]| [/.-] )\d{{1,2}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s*(?:of\s+)?{_MONTH}\.?,?\s*{_SHORT_YEAR}"
    rf"|\d{{1,2}}[/.-]{_MONTH}[/.-]{_SHORT_YEAR}"
    rf"|{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+{_YEAR}"
    # An exported record can go on with the time, and Urdu puts a hamza after a year.
    r")(?=T\d\d:|ء|(?![\w/-]))",
    re.I,
)
_DOB_CUE = re.compile(
    _label(r"d\.?\s?o\.?\s?b")
    + r"\.?|"
    + _label(r"date[\s_-]*of[\s_-]*birth|birth[\s_-]*date|birthday|born(?:\s+on)?")
    + "|"
    + _urdu(r"(?:تاریخِ?|یومِ?)\s?پیدائش")
)
# 14031986 or 19860314. Any reference can look like that, so it has to stand right after the cue.
_UNBROKEN_DOB = re.compile(rf"(?:{_DOB_CUE.pattern})\W{{0,5}}(\d{{8}})(?!\w)")
_DOB_AFTER = re.compile(r"\s*\(\s*(?:dob|d\.o\.b\.?|date\s+of\s+birth)\s*\)", re.I)
_SENTENCE_BREAK = re.compile(r"[.!?۔؟](?:\s|$)|\n")
# Nothing but a line break between them: a form with the date below its label, or a wrapped line.
_NEXT_LINE = re.compile(r"\s*[:|-]?\s*")


def _plausible(date: str) -> bool:
    numbers = _DIGIT_GROUP.findall(date)
    if len(numbers) < 3:  # the month is a word
        return True
    if len(numbers[0]) == 4:
        return 1 <= int(numbers[1]) <= 12 and 1 <= int(numbers[2]) <= 31
    a, b = int(numbers[0]), int(numbers[1])
    return 1 <= a <= 31 and 1 <= b <= 31 and min(a, b) <= 12


def _plausible_unbroken(digits: str) -> bool:
    day_first = f"{digits[:2]}/{digits[2:4]}/{digits[4:]}"
    year_first = f"{digits[:4]}/{digits[4:6]}/{digits[6:]}"
    return any(_DATE.fullmatch(d) and _plausible(d) for d in (day_first, year_first))


def find_dobs(text: str, window: int) -> list[Span]:
    """Dates with a birth cue ("DOB", "date of birth", "born") just before them.

    The cue must be within `window` characters, in the same sentence or right
    at the end of the line above, and with no other date in between, so "DOB
    02/03/1981, loss date 04/05/2025" only marks the first date. A trailing
    "(DOB)" also counts.
    """
    spans = []
    previous_end = 0
    for m in _DATE.finditer(text):
        lo = max(0, m.start() - window, previous_end)
        previous_end = m.end()
        if not _plausible(m.group()):
            continue
        before = text[lo : m.start()]
        cues = list(_DOB_CUE.finditer(before))
        between = before[cues[-1].end() :] if cues else ""
        cue_ok = bool(cues) and (
            _NEXT_LINE.fullmatch(between) is not None or not _SENTENCE_BREAK.search(between)
        )
        if cue_ok or _DOB_AFTER.match(text, m.end()):
            spans.append(Span(m.start(), m.end(), "DOB"))
    spans.extend(
        Span(*m.span(1), "DOB")
        for m in _UNBROKEN_DOB.finditer(text)
        if _plausible_unbroken(m.group(1))
    )
    return spans


# --- the same number again -------------------------------------------------------------

# Types that may only count because of a word beside them, such as "SSN" or "call". Not dates of
# birth: the same date can also be the day of the accident.
_NEEDS_CONTEXT = {"PHONE", "SSN", "CNIC"}


# Figures with at most two signs between them: 219-09-9999, (212) 555-0123.
_NUMBER_RUN = re.compile(r"(?<!\w)\d(?:[ ().-]{0,2}\d)+(?!\w)")


def find_repeats(text: str, values: Iterable[tuple[str, str]]) -> list[Span]:
    """Other places where one of the (label, value) pairs stands, with or without such a word.

    The digits are compared, so "219-09-9999" is also found as "219099999".
    """
    labels = {_digits(value): label for label, value in values if label in _NEEDS_CONTEXT}
    if not labels:
        return []
    longest = max(map(len, labels))
    text, offsets = _visible(plain_characters(text))
    spans = []
    for run in _NUMBER_RUN.finditer(text):
        groups = [g.span() for g in _DIGIT_GROUP.finditer(text, *run.span())]
        i = 0
        while i < len(groups):
            number, found = "", 0
            for j in range(i, len(groups)):
                number += text[slice(*groups[j])]
                if len(number) > longest:
                    break
                if number in labels:
                    found, label = j + 1, labels[number]
            if found:
                start = groups[i][0]
                while start and text[start - 1] in "(+":
                    start -= 1
                spans.append(Span(start, groups[found - 1][1], label))
            i = found or i + 1
    return [_shifted(s, offsets) for s in spans]


def _digits(value: str) -> str:
    return "".join(_DIGIT_GROUP.findall(plain_characters(value)))


# --- all of the above -------------------------------------------------------------------


class RegexLayer:
    """Runs every regex detector. Spans may overlap; the redactor resolves that."""

    labels = ("EMAIL", "PHONE", "CARD", "IBAN", "SSN", "CNIC", "POLICY", "CLAIM", "DOB")

    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()
        # Reference numbers get typed in lower case often enough to ignore case.
        self._policy = [re.compile(p, re.I) for p in self.config.policy_patterns]
        self._claim = [re.compile(p, re.I) for p in self.config.claim_patterns]

    def detect(self, text: str) -> list[Span]:
        text = plain_characters(text)
        spans = self._detect(text)
        visible, offsets = _visible(text)
        if visible != text:
            # Web pages break a long address with a character that nobody sees. The text as it is
            # was read too, because the same character can stand between two words.
            hidden = [_shifted(s, offsets) for s in self._detect(visible)]
            spans += [s for s in hidden if s not in spans]
        return spans

    def _detect(self, text: str) -> list[Span]:
        spans = [
            *find_emails(text),
            *find_cards(text),
            *find_ibans(text),
            *find_ssns(text),
            *find_cnics(text),
            *find_patterns(text, self._policy, "POLICY"),
            *find_patterns(text, self._claim, "CLAIM"),
            *find_dobs(text, self.config.dob_window),
            *find_phones(text),
        ]
        found = {(s.start, s.end) for s in spans}
        repeats = find_repeats(text, [(s.label, s.text(text)) for s in spans])
        return spans + [r for r in repeats if (r.start, r.end) not in found]
