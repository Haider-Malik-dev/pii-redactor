"""Checksum and structure checks used to reject look-alike numbers."""

from __future__ import annotations

import re
import unicodedata

# The digits of every other alphabet as 0-9: \u06f3 in Urdu, \u0663 in Arabic, \uff13 in full width.
ASCII_DIGITS = {
    code: str(digit)
    for code in range(128, 0x20000)
    if (digit := unicodedata.decimal(chr(code), None)) is not None
}

# Characters that are drawn as nothing: soft hyphens, zero-width spaces and joiners, and the marks
# for writing direction that phones put around a copied number.
INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")

# ISO 13616 lengths for the countries most likely to show up in UK, EU,
# Gulf and Pakistani insurance mail. An IBAN from a country not listed here
# is rejected rather than guessed at.
IBAN_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AT": 20, "BE": 16, "BH": 22, "CH": 21, "CY": 28,
    "CZ": 24, "DE": 22, "DK": 18, "EE": 20, "EG": 29, "ES": 24, "FI": 18,
    "FR": 27, "GB": 22, "GR": 27, "HR": 21, "HU": 28, "IE": 22, "IT": 27,
    "JO": 30, "KW": 30, "LT": 20, "LU": 20, "LV": 21, "MT": 31, "NL": 18,
    "NO": 15, "PK": 24, "PL": 28, "PT": 25, "QA": 29, "RO": 24, "SA": 24,
    "SE": 24, "SI": 19, "SK": 24, "TR": 26,
}  # fmt: skip

_IBAN_SHAPE = re.compile(r"[A-Z]{2}\d{2}[A-Z0-9]+")


def luhn_valid(digits: str) -> bool:
    """Luhn (mod 10) check used by payment card numbers."""
    if not digits.isdigit() or len(digits) < 2:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# (prefix range, allowed lengths) for the major card networks. A number that
# passes Luhn but has the wrong length for its prefix is not a card; this is
# what keeps 15-digit IMEIs (which also carry a Luhn digit) out.
_CARD_NETWORKS: list[tuple[str, int, int, set[int]]] = [
    ("amex", 34, 34, {15}),
    ("amex", 37, 37, {15}),
    ("visa", 4, 4, {13, 16, 19}),
    ("mastercard", 51, 55, {16}),
    ("mastercard", 2221, 2720, {16}),
    ("discover", 6011, 6011, {16, 17, 18, 19}),
    ("discover", 644, 649, {16, 17, 18, 19}),
    ("discover", 65, 65, {16, 17, 18, 19}),
    ("jcb", 3528, 3589, {16, 17, 18, 19}),
    ("diners", 300, 305, {14, 16, 17, 18, 19}),
    ("diners", 36, 36, {14, 15, 16, 17, 18, 19}),
    ("diners", 38, 39, {16, 17, 18, 19}),
    ("unionpay", 62, 62, {16, 17, 18, 19}),
]


def card_network(digits: str) -> str | None:
    """The network whose prefix and length match `digits`, ignoring the checksum."""
    if not digits.isdigit():
        return None
    for name, lo, hi, lengths in _CARD_NETWORKS:
        width = len(str(lo))
        if len(digits) in lengths and lo <= int(digits[:width]) <= hi:
            return name
    return None


def iban_valid(iban: str) -> bool:
    """ISO 13616 check: known country, right length, mod 97 == 1.

    `iban` must already be compact (no spaces) and upper-case.
    """
    if not _IBAN_SHAPE.fullmatch(iban):
        return False
    if IBAN_LENGTHS.get(iban[:2]) != len(iban):
        return False
    rearranged = iban[4:] + iban[:4]
    # A=10, B=11, ..., Z=35; int() of a base-36 digit gives exactly that.
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


def ssn_valid(area: str, group: str, serial: str) -> bool:
    """US SSN structure rules: no all-zero part, area not 666 or 900-999.

    SSNs have no check digit, so this only rejects numbers the SSA never issues.
    """
    if area == "000" or area == "666" or area.startswith("9"):
        return False
    return group != "00" and serial != "0000"


def cnic_valid(digits: str) -> bool:
    """Pakistani CNIC structure: 13 digits, first digit a province code 1-7.

    The CNIC has no public check digit; the last digit encodes gender.
    """
    return len(digits) == 13 and digits.isdigit() and digits[0] in "1234567"
