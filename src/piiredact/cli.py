from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from piiredact.config import ConfigError, Settings
from piiredact.corpus import DEFAULT_DOCS, DEFAULT_SEED, generate, load_jsonl, save_jsonl
from piiredact.evaluate import corpus_summary, evaluate, format_layer
from piiredact.ner import NerUnavailable, SpacyDetector
from piiredact.redactor import Redactor, UnknownPlaceholderError, restore
from piiredact.vault import Vault, VaultError

app = typer.Typer(
    help="Replace personal data in text with placeholders, and put it back afterwards.",
    no_args_is_help=True,
    add_completion=False,
)


class NerMode(StrEnum):
    auto = "auto"
    on = "on"
    off = "off"


class MatchMode(StrEnum):
    exact = "exact"
    overlap = "overlap"


class OnUnknown(StrEnum):
    keep = "keep"
    remove = "remove"
    error = "raise"


FileArgument = Annotated[str, typer.Argument(help="Text file, or - for standard input.")]
NerOption = Annotated[
    NerMode | None,
    typer.Option(help="spaCy names and addresses. Default: $PIIREDACT_NER or auto."),
]
ConfigOption = Annotated[
    Path | None,
    typer.Option(
        "--config",
        exists=True,
        dir_okay=False,
        help="TOML file with policy and claim patterns. Default: $PIIREDACT_CONFIG.",
    ),
]


@app.callback()
def _utf8_streams() -> None:
    # On Windows, pipes and redirected files use the local code page by default. It can't
    # hold every name, and `restore` reads files as UTF-8. Line ends go through unchanged, so
    # that the offsets fit the file and a restored text ends its lines as before.
    sys.stdin.reconfigure(encoding="utf-8-sig", newline="")
    sys.stdout.reconfigure(encoding="utf-8", newline="")
    sys.stderr.reconfigure(encoding="utf-8")


@app.command()
def redact(
    file: FileArgument,
    vault: Annotated[
        Path | None,
        typer.Option(help="Write the placeholder-to-value mapping here (it holds the originals)."),
    ] = None,
    append: Annotated[
        bool,
        typer.Option(
            "--append",
            help="Continue the mapping already in --vault, so a value keeps its placeholder "
            "across files.",
        ),
    ] = False,
    ner: NerOption = None,
    config: ConfigOption = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print text, vault and entities as JSON.")
    ] = False,
) -> None:
    """Print FILE with every detected value replaced by a placeholder."""
    if append and vault is None:
        _fail("--append needs --vault")
    if vault is not None and vault.exists() and Path(file).exists() and vault.samefile(file):
        _fail(f"--vault {vault} is the text itself and would be overwritten")
    settings = _settings(config)
    try:
        redactor = Redactor.from_settings(settings, ner.value if ner else None)
    except (ConfigError, NerUnavailable) as exc:
        _fail(str(exc))
    earlier = _read_vault(vault) if append and vault.exists() else None
    try:
        result = redactor.redact(_read(file), earlier)
    except VaultError as exc:  # its second half is advice for Python callers
        _fail(str(exc).partition(";")[0])
    if vault is not None:
        try:
            vault.write_text(json.dumps(result.vault.to_dict(), indent=2), encoding="utf-8")
        except OSError as exc:
            _fail(f"could not write {vault}: {exc}")
    if as_json:
        entities = [e.__dict__ for e in result.entities]
        payload = {"text": result.text, "vault": result.vault.to_dict(), "entities": entities}
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    typer.echo(result.text, nl=not result.text.endswith("\n"))
    counts = Counter(e.label for e in result.entities)
    summary = ", ".join(f"{label} {n}" for label, n in counts.most_common()) or "nothing"
    typer.echo(f"Redacted: {summary}.", err=True)
    if vault is None and result.entities:
        typer.echo("No --vault given, so this output can't be restored.", err=True)


@app.command(name="restore")
def restore_command(
    file: FileArgument,
    vault: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Vault written by `redact`.")
    ],
    on_unknown: Annotated[
        OnUnknown, typer.Option(help="What to do with placeholders the vault doesn't have.")
    ] = OnUnknown.keep,
) -> None:
    """Print FILE with placeholders replaced by the values in the vault."""
    mapping = _read_vault(vault)
    try:
        result = restore(_read(file), mapping, on_unknown.value)
    except UnknownPlaceholderError as exc:
        _fail(str(exc))
    typer.echo(result.text, nl=not result.text.endswith("\n"))
    if result.unknown:
        typer.echo(f"Not in the vault: {', '.join(result.unknown)}", err=True)
    if result.missing:
        typer.echo(f"Never used: {', '.join(result.missing)}", err=True)


@app.command(name="eval")
def eval_command(
    docs: Annotated[int, typer.Option(min=1, help="Synthetic documents to generate.")] = (
        DEFAULT_DOCS
    ),
    seed: Annotated[int, typer.Option(help="Seed for the synthetic corpus.")] = DEFAULT_SEED,
    corpus: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Score a JSONL corpus instead."),
    ] = None,
    match: Annotated[
        MatchMode, typer.Option(help="exact: same start, end and type. overlap: any overlap.")
    ] = MatchMode.exact,
    ner: NerOption = None,
    config: ConfigOption = None,
) -> None:
    """Precision, recall and F1 per entity type, with and without the spaCy layer."""
    settings = _settings(config)
    mode = ner.value if ner else settings.ner
    try:
        detector_config = settings.detector_config()
    except ConfigError as exc:
        _fail(str(exc))
    if corpus is not None:
        documents = load_jsonl(corpus)
        typer.echo(f"corpus: {corpus}")
    else:
        documents = generate(docs, seed)
        typer.echo(f"corpus: synthetic, seed {seed}")
    typer.echo(corpus_summary(documents))
    typer.echo(f"matching: {match.value}\n")

    regex_only = evaluate("regex only", documents, Redactor(detector_config), match.value)
    typer.echo(format_layer(regex_only))
    if mode == "off":
        return
    try:
        detector = SpacyDetector(settings.spacy_model)
    except NerUnavailable as exc:
        if mode == "on":
            _fail(str(exc))
        typer.echo(f"\nspaCy layer not run: {exc}")
        return
    name = f"regex + spaCy {detector.model} {detector.version}"
    with_ner = evaluate(name, documents, Redactor(detector_config, detector), match.value)
    typer.echo("\n" + format_layer(with_ner))


@app.command(name="corpus")
def corpus_command(
    out: Annotated[Path, typer.Argument(dir_okay=False, help="JSONL file to write.")],
    docs: Annotated[int, typer.Option(min=1)] = DEFAULT_DOCS,
    seed: int = DEFAULT_SEED,
) -> None:
    """Write the labelled synthetic corpus as JSON lines."""
    documents = generate(docs, seed)
    try:
        save_jsonl(documents, out)
    except OSError as exc:
        _fail(f"could not write {out}: {exc}")
    typer.echo(f"Wrote {len(documents)} documents to {out}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run("piiredact.api:create_app", factory=True, host=host, port=port)


def _settings(config: Path | None) -> Settings:
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        _fail(str(exc))
    return replace(settings, config_path=config) if config else settings


def _read_vault(path: Path) -> Vault:
    try:
        mapping = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(mapping, dict):
            raise VaultError("not a JSON object of placeholders and values")
        return Vault.from_dict(mapping)
    except (OSError, ValueError) as exc:  # VaultError is a ValueError
        _fail(f"could not read {path}: {exc}")


def _read(file: str) -> str:
    try:
        if file == "-":
            return sys.stdin.read()
        with Path(file).open(encoding="utf-8-sig", newline="") as f:  # tolerate a BOM
            return f.read()
    except (OSError, UnicodeDecodeError) as exc:
        _fail(f"could not read {'standard input' if file == '-' else file}: {exc}")


def _fail(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)
