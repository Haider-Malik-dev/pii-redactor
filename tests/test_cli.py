import json

import pytest
from typer.testing import CliRunner

from piiredact import cli
from piiredact.ner import NerUnavailable

runner = CliRunner()

NOTE = (
    "Claim CLM-25-004512, policy MTR-2025-0048213.\n"
    "Customer email: sara.k@example.com, mobile 0301-0001234.\n"
    "Second contact: sara.k@example.com\n"
)


@pytest.fixture
def note(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text(NOTE, encoding="utf-8")
    return path


def test_redact_then_restore_with_a_vault_file(tmp_path, note):
    vault = tmp_path / "vault.json"
    result = runner.invoke(cli.app, ["redact", str(note), "--ner", "off", "--vault", str(vault)])
    assert result.exit_code == 0, result.output
    assert result.stdout == (
        "Claim [CLAIM_1], policy [POLICY_1].\n"
        "Customer email: [EMAIL_1], mobile [PHONE_1].\n"
        "Second contact: [EMAIL_1]\n"
    )
    assert "Redacted: EMAIL 2, CLAIM 1, POLICY 1, PHONE 1." in result.stderr
    assert json.loads(vault.read_text(encoding="utf-8"))["[EMAIL_1]"] == "sara.k@example.com"

    reply = tmp_path / "reply.txt"
    reply.write_text("Wrote to [EMAIL_1] about [CLAIM_1] and [CARD_1].", encoding="utf-8")
    result = runner.invoke(cli.app, ["restore", str(reply), "--vault", str(vault)])
    assert result.exit_code == 0, result.output
    assert result.stdout == "Wrote to sara.k@example.com about CLM-25-004512 and [CARD_1].\n"
    assert "Not in the vault: [CARD_1]" in result.stderr
    assert "Never used: [POLICY_1], [PHONE_1]" in result.stderr


def test_redact_reads_stdin_and_prints_json():
    result = runner.invoke(cli.app, ["redact", "-", "--ner", "off", "--json"], input=NOTE)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["vault"]["[PHONE_1]"] == "0301-0001234"
    first = payload["entities"][0]
    assert first == {"label": "CLAIM", "start": 6, "end": 19, "placeholder": "[CLAIM_1]"}
    assert NOTE[first["start"] : first["end"]] == "CLM-25-004512"


def test_redact_warns_when_output_cannot_be_restored(note):
    result = runner.invoke(cli.app, ["redact", str(note), "--ner", "off"])
    assert result.exit_code == 0
    assert "can't be restored" in result.stderr


def test_redact_uses_a_config_file(tmp_path):
    config = tmp_path / "piiredact.toml"
    config.write_text("[policy]\npatterns = ['\\bACME-\\d{6}\\b']\n", encoding="utf-8")
    text = tmp_path / "in.txt"
    text.write_text("Policy ACME-123456, old ref MTR-2025-0048213.", encoding="utf-8")
    result = runner.invoke(cli.app, ["redact", str(text), "--ner", "off", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert result.stdout == "Policy [POLICY_1], old ref MTR-2025-0048213.\n"


def test_restore_rejects_a_bad_vault_and_unknown_placeholders(tmp_path):
    vault = tmp_path / "vault.json"
    vault.write_text('{"EMAIL_1": "x@example.com"}', encoding="utf-8")
    reply = tmp_path / "reply.txt"
    reply.write_text("[EMAIL_2]", encoding="utf-8")
    result = runner.invoke(cli.app, ["restore", str(reply), "--vault", str(vault)])
    assert result.exit_code == 1
    assert "not a placeholder" in result.stderr

    vault.write_text('{"[EMAIL_1]": "x@example.com"}', encoding="utf-8")
    args = ["restore", str(reply), "--vault", str(vault), "--on-unknown", "raise"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 1
    assert "[EMAIL_2] is not in this request's vault" in result.stderr


def test_eval_regex_only():
    result = runner.invoke(cli.app, ["eval", "--docs", "20", "--seed", "3", "--ner", "off"])
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("corpus: synthetic, seed 3\n20 documents")
    assert "regex only" in result.stdout
    assert "round trip: 20 / 20 documents restored exactly" in result.stdout
    assert "spaCy" not in result.stdout


def test_eval_reports_when_spacy_is_unavailable(monkeypatch):
    def unavailable(model):
        raise NerUnavailable("spaCy is not installed.")

    monkeypatch.setattr(cli, "SpacyDetector", unavailable)
    result = runner.invoke(cli.app, ["eval", "--docs", "5"])
    assert result.exit_code == 0, result.output
    assert result.stdout.rstrip().endswith("spaCy layer not run: spaCy is not installed.")

    result = runner.invoke(cli.app, ["eval", "--docs", "5", "--ner", "on"])
    assert result.exit_code == 1
    assert "spaCy is not installed." in result.stderr


def test_corpus_file_round_trips_through_eval(tmp_path):
    out = tmp_path / "corpus.jsonl"
    result = runner.invoke(cli.app, ["corpus", str(out), "--docs", "12", "--seed", "5"])
    assert result.exit_code == 0, result.output
    assert len(out.read_text(encoding="utf-8").splitlines()) == 12
    result = runner.invoke(cli.app, ["eval", "--corpus", str(out), "--ner", "off"])
    assert result.exit_code == 0, result.output
    assert f"corpus: {out}\n12 documents" in result.stdout


def test_bad_environment_setting_is_reported(monkeypatch, note):
    monkeypatch.setenv("PIIREDACT_NER", "sometimes")
    result = runner.invoke(cli.app, ["redact", str(note)])
    assert result.exit_code == 1
    assert "PIIREDACT_NER must be one of auto, on, off" in result.stderr
