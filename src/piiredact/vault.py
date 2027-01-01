"""Per-request mapping between placeholders and the values they replace."""

from __future__ import annotations

import re
from collections.abc import Iterator

from piiredact.checksums import ASCII_DIGITS, INVISIBLE
from piiredact.spans import LABELS

PLACEHOLDER = re.compile(r"\[([A-Z]+)_([1-9]\d*)\]")

# What restore() accepts as a placeholder: the canonical "[EMAIL_1]" plus the
# variants models tend to write back ("[email_1]", "[EMAIL 1]", Markdown-escaped
# "\[EMAIL\_1\]", or "EMAIL_1" with the brackets dropped).
PLACEHOLDER_LIKE = re.compile(
    r"\\?\[\s*(?P<label>[A-Za-z]+)\\?[ _-]?(?P<num>\d+)\s*\\?\]"
    r"|\b(?P<bare_label>[A-Z]+)_(?P<bare_num>\d+)\b"
)

_COMPACT_LABELS = {"PHONE", "CARD", "IBAN", "SSN", "CNIC"}


class VaultError(ValueError):
    pass


def canonical(m: re.Match[str]) -> str | None:
    """`[LABEL_N]` for a PLACEHOLDER_LIKE match, or None if the label isn't ours."""
    label = (m.group("label") or m.group("bare_label")).upper()
    num = m.group("num") or m.group("bare_num")
    return f"[{label}_{int(num)}]" if label in LABELS else None


def normalise(label: str, value: str) -> str:
    """The key that decides whether two surface forms are 'the same value'.

    "0301-0001234" and "0301 0001234" share a placeholder; so do
    "Ayesha Khan" and "ayesha  khan", and a number in Urdu digits and the same one in
    0-9. Characters that nobody sees don't count. Restore always writes back the first
    surface form seen.
    """
    value = INVISIBLE.sub("", value.translate(ASCII_DIGITS))
    if label in _COMPACT_LABELS:
        return re.sub(r"[^0-9A-Za-z]", "", value).upper()
    return " ".join(value.split()).casefold()


class Vault:
    """Typed placeholders such as `[EMAIL_1]`, numbered per label, one per distinct value.

    A vault belongs to one request. It holds the original values, so treat it
    like the text it came from: don't log it or keep it longer than the request.
    """

    def __init__(self) -> None:
        self._by_key: dict[tuple[str, str], str] = {}
        self._values: dict[str, str] = {}
        self._last: dict[str, int] = {}
        self._reserved: set[str] = set()

    def placeholder_for(self, label: str, value: str) -> str:
        if label not in LABELS:
            raise VaultError(f"unknown label {label!r}")
        key = (label, normalise(label, value))
        if key in self._by_key:
            return self._by_key[key]
        n = self._last.get(label, 0)
        while True:
            n += 1
            placeholder = f"[{label}_{n}]"
            if placeholder not in self._reserved:
                break
        self._last[label] = n
        self._by_key[key] = placeholder
        self._values[placeholder] = value
        return placeholder

    def reserve_in(self, text: str) -> None:
        """Keep placeholder-shaped text that is already in the input out of the numbering.

        Without this, an input containing a literal "[EMAIL_1]" (or a variant
        restore() would accept) could have that string restored to somebody's
        real address later.
        """
        for m in PLACEHOLDER_LIKE.finditer(text):
            placeholder = canonical(m)
            if placeholder is None:
                continue
            if placeholder in self._values:
                raise VaultError(
                    f"{placeholder} appears in the input but is already assigned; "
                    "call reserve_in() on every text before redacting any of them"
                )
            self._reserved.add(placeholder)

    def value_of(self, placeholder: str) -> str | None:
        return self._values.get(placeholder)

    def placeholders(self) -> list[str]:
        return list(self._values)

    def items(self) -> Iterator[tuple[str, str]]:
        return iter(self._values.items())

    def labelled_values(self) -> list[tuple[str, str]]:
        return [(p[1:].rpartition("_")[0], value) for p, value in self._values.items()]

    def __contains__(self, placeholder: object) -> bool:
        return placeholder in self._values

    def __len__(self) -> int:
        return len(self._values)

    def to_dict(self) -> dict[str, str]:
        return dict(self._values)

    @classmethod
    def from_dict(cls, mapping: dict[str, str]) -> Vault:
        vault = cls()
        for placeholder, value in mapping.items():
            m = PLACEHOLDER.fullmatch(placeholder)
            if not m or m.group(1) not in LABELS:
                raise VaultError(f"not a placeholder: {placeholder!r}")
            if not isinstance(value, str):
                raise VaultError(f"value for {placeholder} must be a string")
            label, n = m.group(1), int(m.group(2))
            vault._values[placeholder] = value
            vault._by_key[(label, normalise(label, value))] = placeholder
            vault._last[label] = max(vault._last.get(label, 0), n)
        return vault
