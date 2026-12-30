import json
import os
import subprocess
import sys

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


def _piped(*args, stdin=b""):
    """Run the CLI in its own process, with the pipes Windows gives it by default."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    command = [sys.executable, "-m", "piiredact", *args]
    return subprocess.run(command, input=stdin, capture_output=True, env=env)


def test_piped_text_is_utf8_in_both_directions(tmp_path):
    # "Ayesha" in Urdu is not in cp1252; the accent and the curly quote are, as other bytes.
    text = "\u0639\u0627\u0626\u0634\u06c1 and Ren\u00e9e\u2019s brother, a@example.com\n"
    vault, redacted = tmp_path / "vault.json", tmp_path / "redacted.txt"

    done = _piped("redact", "-", "--ner", "off", "--vault", str(vault), stdin=text.encode())
    assert done.returncode == 0, done.stderr.decode()
    assert done.stdout.decode().splitlines() == [
        text.replace("a@example.com", "[EMAIL_1]").rstrip()
    ]

    redacted.write_bytes(done.stdout)
    done = _piped("restore", str(redacted), "--vault", str(vault))
    assert done.returncode == 0, done.stderr.decode()
    assert done.stdout.decode().splitlines() == [text.rstrip()]


@pytest.mark.parametrize("source", ["-", "note.txt"])
def test_windows_line_ends_are_kept_and_counted(tmp_path, source):
    text = "Dear team,\r\n\r\ncall 0301-0001234\r\nor a@example.com\n"
    raw = text.encode()
    (tmp_path / "note.txt").write_bytes(raw)
    file = source if source == "-" else str(tmp_path / source)
    vault, redacted = tmp_path / "vault.json", tmp_path / "redacted.txt"

    args = ("redact", file, "--ner", "off")
    payload = json.loads(_piped(*args, "--json", stdin=raw).stdout)
    assert [text[e["start"] : e["end"]] for e in payload["entities"]] == [
        "0301-0001234",
        "a@example.com",
    ]
    redacted.write_bytes(_piped(*args, "--vault", str(vault), stdin=raw).stdout)
    assert redacted.read_bytes() == b"Dear team,\r\n\r\ncall [PHONE_1]\r\nor [EMAIL_1]\n"
    assert _piped("restore", str(redacted), "--vault", str(vault)).stdout == raw


def test_stdin_that_is_not_utf8_is_reported():
    done = _piped("redact", "-", "--ner", "off", stdin="Ren\u00e9e".encode("cp1252"))
    assert done.returncode == 1
    assert "could not read standard input" in done.stderr.decode()


def test_redact_reads_stdin_and_prints_json():
    result = runner.invoke(cli.app, ["redact", "-", "--ner", "off", "--json"], input=NOTE)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["vault"]["[PHONE_1]"] == "0301-0001234"
    first = payload["entities"][0]
    assert first == {"label": "CLAIM", "start": 6, "end": 19, "placeholder": "[CLAIM_1]"}
    assert NOTE[first["start"] : first["end"]] == "CLM-25-004512"


def test_the_vault_never_replaces_the_text(note, monkeypatch):
    monkeypatch.chdir(note.parent)
    for vault in ("note.txt", str(note)):
        result = runner.invoke(cli.app, ["redact", "note.txt", "--ner", "off", "--vault", vault])
        assert (result.exit_code, "would be overwritten" in result.stderr) == (1, True)
    assert note.read_text(encoding="utf-8") == NOTE
    result = runner.invoke(cli.app, ["redact", "none.txt", "--ner", "off", "--vault", "note.txt"])
    assert "could not read none.txt" in result.stderr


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


def test_a_vault_or_corpus_that_cannot_be_written_is_reported(tmp_path, note):
    missing = str(tmp_path / "none" / "out.json")
    for args in (["redact", str(note), "--ner", "off", "--vault", missing], ["corpus", missing]):
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 1
        assert "could not write" in result.stderr
        assert result.stdout == ""  # without its vault the text could not be restored


def test_append_continues_the_vault_of_an_earlier_file(tmp_path, note):
    vault = str(tmp_path / "vault.json")
    args = ["--ner", "off", "--vault", vault, "--append"]
    first = runner.invoke(cli.app, ["redact", str(note), *args])  # nothing to continue yet
    assert first.exit_code == 0, first.output
    text = "Copy SARA.K@example.com and b@example.com."
    second = runner.invoke(cli.app, ["redact", "-", *args], input=text)
    assert second.exit_code == 0, second.output
    assert second.stdout == "Copy [EMAIL_1] and [EMAIL_2].\n"

    for redacted, original in ((first, NOTE), (second, text.replace("SARA.K", "sara.k") + "\n")):
        restored = runner.invoke(cli.app, ["restore", "-", "--vault", vault], input=redacted.stdout)
        assert restored.stdout == original


def test_append_reports_what_it_cannot_continue(tmp_path, note):
    vault = tmp_path / "vault.json"
    result = runner.invoke(cli.app, ["redact", str(note), "--ner", "off", "--append"])
    assert (result.exit_code, "--append needs --vault" in result.stderr) == (1, True)

    args = ["--ner", "off", "--vault", str(vault), "--append"]
    vault.write_text("[]", encoding="utf-8")
    result = runner.invoke(cli.app, ["redact", str(note), *args])
    assert (result.exit_code, "not a JSON object" in result.stderr) == (1, True)
    assert vault.read_text(encoding="utf-8") == "[]"

    vault.write_text('{"[EMAIL_1]": "x@example.com"}', encoding="utf-8")
    result = runner.invoke(cli.app, ["redact", "-", *args], input="Already redacted: [EMAIL_1]")
    assert result.exit_code == 1
    assert "[EMAIL_1] appears in the input but is already assigned" in result.stderr
    assert "reserve_in" not in result.stderr
