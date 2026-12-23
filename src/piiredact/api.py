"""HTTP API. Run with: uvicorn piiredact.api:create_app --factory

The service keeps nothing between requests. /redact returns the vault to the
caller, who sends it back with /restore. The vault holds the original values,
so it should go no further than the caller's own process.
"""

from __future__ import annotations

from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from piiredact import __version__
from piiredact.config import Settings
from piiredact.redactor import Redactor, UnknownPlaceholderError, restore
from piiredact.vault import Vault, VaultError

MAX_TEXT = 200_000


class RedactRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    vault: dict[str, str] | None = Field(
        default=None,
        description="Vault from an earlier call in the same conversation, so a value "
        "keeps its placeholder.",
    )


class EntityOut(BaseModel):
    label: str
    start: int = Field(description="Offset into the original text.")
    end: int
    placeholder: str


class RedactResponse(BaseModel):
    text: str
    vault: dict[str, str]
    entities: list[EntityOut]


class RestoreRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    vault: dict[str, str]
    on_unknown: Literal["keep", "remove", "raise"] = "keep"


class RestoreResponse(BaseModel):
    text: str
    unknown: list[str] = Field(description="Placeholders in the text that the vault doesn't have.")
    missing: list[str] = Field(description="Vault placeholders that didn't appear in the text.")


def create_app(redactor: Redactor | None = None, settings: Settings | None = None) -> FastAPI:
    redactor = redactor or Redactor.from_settings(settings or Settings.from_env())
    # Endpoints are plain `def`, so FastAPI runs them in a thread pool. spaCy
    # doesn't promise that one pipeline is safe to call from several threads.
    lock = Lock()
    ner = redactor.ner
    ner_name = None if ner is None else getattr(ner, "model", type(ner).__name__)

    app = FastAPI(title="pii-redactor", version=__version__)

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "ner": ner_name}

    @app.post("/redact")
    def redact(request: RedactRequest) -> RedactResponse:
        try:
            vault = Vault.from_dict(request.vault) if request.vault else None
            with lock:
                result = redactor.redact(request.text, vault)
        except VaultError as exc:
            raise HTTPException(422, str(exc)) from exc
        return RedactResponse(
            text=result.text,
            vault=result.vault.to_dict(),
            entities=[EntityOut(**e.__dict__) for e in result.entities],
        )

    @app.post("/restore")
    def restore_text(request: RestoreRequest) -> RestoreResponse:
        try:
            result = restore(request.text, Vault.from_dict(request.vault), request.on_unknown)
        except (VaultError, UnknownPlaceholderError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return RestoreResponse(text=result.text, unknown=result.unknown, missing=result.missing)

    return app
