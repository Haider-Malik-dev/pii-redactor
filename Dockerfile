FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIIREDACT_NER=on

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[ner]"

# Install the spaCy model at build time so the container starts offline.
# PIIREDACT_NER=on makes startup fail loudly if it is missing.
RUN python -m spacy download en_core_web_sm

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
CMD ["uvicorn", "piiredact.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
