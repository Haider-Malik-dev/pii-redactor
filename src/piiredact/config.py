"""Detector configuration: insurance reference formats and the DOB context window."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

# Formats used by the synthetic corpus. Real insurers will have their own;
# put them in a TOML file (see examples/piiredact.toml).
DEFAULT_POLICY_PATTERNS: tuple[str, ...] = (
    r"\b(?:MTR|HOM|TRV|HLT|LIF)-\d{4}-\d{7}\b",
    r"\bPOL\d{8}\b",
)
DEFAULT_CLAIM_PATTERNS: tuple[str, ...] = (
    r"\bCLM-\d{2}-\d{6}\b",
    r"\bCL/\d{4}/\d{5}\b",
)
DEFAULT_DOB_WINDOW = 40


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DetectorConfig:
    policy_patterns: tuple[str, ...] = DEFAULT_POLICY_PATTERNS
    claim_patterns: tuple[str, ...] = DEFAULT_CLAIM_PATTERNS
    # How many characters before a date a cue like "DOB" or "born" may sit.
    dob_window: int = DEFAULT_DOB_WINDOW

    def __post_init__(self) -> None:
        for pattern in (*self.policy_patterns, *self.claim_patterns):
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ConfigError(f"invalid pattern {pattern!r}: {exc}") from exc
        if self.dob_window < 1:
            raise ConfigError("dob.window must be a positive number of characters")

    @classmethod
    def from_toml(cls, path: str | Path) -> DetectorConfig:
        """Read a config file. Missing sections keep their defaults.

        ```toml
        [policy]
        patterns = ['\\bMTR-\\d{4}-\\d{7}\\b']
        [claim]
        patterns = ['\\bCLM-\\d{2}-\\d{6}\\b']
        [dob]
        window = 40
        ```
        """
        try:
            data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"could not read {path}: {exc}") from exc
        return cls(
            policy_patterns=_patterns(data, "policy", DEFAULT_POLICY_PATTERNS),
            claim_patterns=_patterns(data, "claim", DEFAULT_CLAIM_PATTERNS),
            dob_window=int(data.get("dob", {}).get("window", DEFAULT_DOB_WINDOW)),
        )


def _patterns(data: dict, section: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = data.get(section, {}).get("patterns")
    if value is None:
        return default
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise ConfigError(f"{section}.patterns must be a list of strings")
    return tuple(value)
