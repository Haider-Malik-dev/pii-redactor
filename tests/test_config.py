import re
from pathlib import Path

import pytest

from piiredact.config import (
    DEFAULT_CLAIM_PATTERNS,
    ConfigError,
    DetectorConfig,
    Settings,
)


def test_toml_overrides_only_the_sections_present(tmp_path):
    path = tmp_path / "cfg.toml"
    path.write_text(
        "[policy]\npatterns = ['\\bZX\\d{5}\\b']\n\n[dob]\nwindow = 25\n",
        encoding="utf-8",
    )
    config = DetectorConfig.from_toml(path)
    assert config.policy_patterns == (r"\bZX\d{5}\b",)
    assert config.claim_patterns == DEFAULT_CLAIM_PATTERNS
    assert config.dob_window == 25


def test_invalid_regex_is_reported_with_the_pattern(tmp_path):
    path = tmp_path / "cfg.toml"
    path.write_text("[claim]\npatterns = ['CLM-(']\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="CLM-"):
        DetectorConfig.from_toml(path)


def test_patterns_must_be_a_list_of_strings(tmp_path):
    path = tmp_path / "cfg.toml"
    path.write_text("[policy]\npatterns = 'MTR'\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="list of strings"):
        DetectorConfig.from_toml(path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[polcy]\npatterns = ['MTR']\n", "unknown section [polcy]"),
        ("[policy]\npattern = ['MTR']\n", "unknown setting policy.pattern "),
        ("policy = ['MTR']\n", "written as [policy]"),
        ("[dob]\nwindow = 'wide'\n", "dob.window must be a whole number, not 'wide'"),
        ("[dob]\nwindow = 40.5\n", "dob.window must be a whole number"),
        ("[policy]\npatterns = ['Caf\u00e9']\n", "could not read"),
    ],
)
def test_mistakes_in_the_file_are_named(tmp_path, content, message):
    path = tmp_path / "cfg.toml"
    path.write_text(content, encoding="cp1252")
    with pytest.raises(ConfigError, match=re.escape(message)):
        DetectorConfig.from_toml(path)


def test_a_byte_order_mark_is_no_mistake(tmp_path):
    path = tmp_path / "cfg.toml"
    path.write_text("[dob]\nwindow = 25\n", encoding="utf-8-sig")  # as saved by Notepad
    assert DetectorConfig.from_toml(path).dob_window == 25


def test_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError):
        DetectorConfig.from_toml(tmp_path / "nope.toml")


def test_example_config_spells_out_the_defaults():
    example = Path(__file__).parent.parent / "examples" / "piiredact.toml"
    assert DetectorConfig.from_toml(example) == DetectorConfig()


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    assert Settings.from_env() == Settings()
    config = tmp_path / "piiredact.toml"
    config.write_text("[dob]\nwindow = 25\n", encoding="utf-8")
    monkeypatch.setenv("PIIREDACT_NER", "OFF")
    monkeypatch.setenv("PIIREDACT_SPACY_MODEL", "en_core_web_md")
    monkeypatch.setenv("PIIREDACT_CONFIG", str(config))
    settings = Settings.from_env()
    assert (settings.ner, settings.spacy_model) == ("off", "en_core_web_md")
    assert settings.detector_config().dob_window == 25


def test_settings_reject_unknown_ner_mode():
    with pytest.raises(ConfigError, match="PIIREDACT_NER"):
        Settings(ner="maybe")
