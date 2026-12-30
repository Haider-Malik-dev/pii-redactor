"""Detector configuration (reference formats, DOB window) and environment settings."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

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
            data = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:  # not TOML, or not UTF-8
            raise ConfigError(f"could not read {path}: {exc}") from exc
        _check_names(data, path)
        window = data.get("dob", {}).get("window", DEFAULT_DOB_WINDOW)
        if type(window) is not int:
            raise ConfigError(f"dob.window must be a whole number, not {window!r}")
        return cls(
            policy_patterns=_patterns(data, "policy", DEFAULT_POLICY_PATTERNS),
            claim_patterns=_patterns(data, "claim", DEFAULT_CLAIM_PATTERNS),
            dob_window=window,
        )


_KEYS = {"policy": "patterns", "claim": "patterns", "dob": "window"}


def _check_names(data: dict, path: str | Path) -> None:
    """A misspelt name would leave the defaults in place, and real policy numbers in the text."""
    for section, values in data.items():
        if section not in _KEYS:
            raise ConfigError(f"unknown section [{section}] in {path}, expected {_listed(_KEYS)}")
        if not isinstance(values, dict):
            raise ConfigError(f"{section} in {path} must be a section, written as [{section}]")
        for key in values:
            if key != _KEYS[section]:
                raise ConfigError(
                    f"unknown setting {section}.{key} in {path}, expected {_KEYS[section]}"
                )


def _listed(names: Iterable[str]) -> str:
    return " or ".join(f"[{name}]" for name in names)


def _patterns(data: dict, section: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = data.get(section, {}).get("patterns")
    if value is None:
        return default
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise ConfigError(f"{section}.patterns must be a list of strings")
    return tuple(value)


NER_MODES = ("auto", "on", "off")


@dataclass(frozen=True)
class Settings:
    """What the CLI and the HTTP service read from the environment (and `.env`)."""

    ner: str = "auto"  # auto: use spaCy if it and the model are installed
    spacy_model: str = "en_core_web_sm"
    config_path: Path | None = None

    def __post_init__(self) -> None:
        if self.ner not in NER_MODES:
            raise ConfigError(f"PIIREDACT_NER must be one of {', '.join(NER_MODES)}")

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        config_path = os.getenv("PIIREDACT_CONFIG")
        return cls(
            ner=os.getenv("PIIREDACT_NER", "auto").strip().lower(),
            spacy_model=os.getenv("PIIREDACT_SPACY_MODEL", "en_core_web_sm"),
            config_path=Path(config_path) if config_path else None,
        )

    def detector_config(self) -> DetectorConfig:
        if self.config_path is None:
            return DetectorConfig()
        return DetectorConfig.from_toml(self.config_path)
