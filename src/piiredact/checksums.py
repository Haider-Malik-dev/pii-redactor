"""Checksum and structure checks used to reject look-alike numbers."""

from __future__ import annotations

import re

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
