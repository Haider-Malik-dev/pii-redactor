import pytest


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    # A developer's .env or shell shouldn't change what the tests see.
    # No test may reach the real API, so drop any credentials the shell has.
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_MODEL",
        "LLM_MODEL",
        "PIIREDACT_NER",
        "PIIREDACT_SPACY_MODEL",
        "PIIREDACT_CONFIG",
    ):
        monkeypatch.delenv(name, raising=False)
