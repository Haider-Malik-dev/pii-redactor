import pytest
from fastapi.testclient import TestClient

from piiredact.api import create_app
from piiredact.config import Settings
from piiredact.redactor import Redactor
from tests.fakes import FixedDetector

TEXT = "Mr Bilal Ahmed (bilal@example.com) asked about CLM-25-004512."


@pytest.fixture
def client():
    redactor = Redactor(ner=FixedDetector("PERSON", "Bilal Ahmed"))
    return TestClient(create_app(redactor))


def test_health_names_the_ner_layer(client):
    assert client.get("/health").json() == {"status": "ok", "ner": "FixedDetector"}
    regex_only = TestClient(create_app(settings=Settings(ner="off")))
    assert regex_only.get("/health").json() == {"status": "ok", "ner": None}


def test_redact_and_restore_round_trip(client):
    response = client.post("/redact", json={"text": TEXT})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Mr [PERSON_1] ([EMAIL_1]) asked about [CLAIM_1]."
    assert body["vault"] == {
        "[PERSON_1]": "Bilal Ahmed",
        "[EMAIL_1]": "bilal@example.com",
        "[CLAIM_1]": "CLM-25-004512",
    }
    assert body["entities"][0] == {
        "label": "PERSON",
        "start": 3,
        "end": 14,
        "placeholder": "[PERSON_1]",
    }

    reply = "Dear [PERSON_1], your claim [CLAIM_1] is approved. Ref [POLICY_9]."
    response = client.post("/restore", json={"text": reply, "vault": body["vault"]})
    assert response.json() == {
        "text": "Dear Bilal Ahmed, your claim CLM-25-004512 is approved. Ref [POLICY_9].",
        "unknown": ["[POLICY_9]"],
        "missing": ["[EMAIL_1]"],
    }


def test_redact_continues_an_existing_vault(client):
    first = client.post("/redact", json={"text": "Email bilal@example.com"}).json()
    second = client.post(
        "/redact",
        json={"text": "Also other@example.com and bilal@example.com", "vault": first["vault"]},
    ).json()
    assert second["text"] == "Also [EMAIL_2] and [EMAIL_1]"
    assert len(second["vault"]) == 2


def test_restore_errors_are_422(client):
    response = client.post("/restore", json={"text": "x", "vault": {"EMAIL_1": "a@example.com"}})
    assert response.status_code == 422
    response = client.post(
        "/restore",
        json={"text": "[EMAIL_2]", "vault": {"[EMAIL_1]": "a@example.com"}, "on_unknown": "raise"},
    )
    assert response.status_code == 422
    assert "[EMAIL_2]" in response.json()["detail"]


def test_request_validation(client):
    assert client.post("/redact", json={}).status_code == 422
    assert client.post("/redact", json={"text": "x" * 200_001}).status_code == 422
    response = client.post("/restore", json={"text": "x", "vault": {}, "on_unknown": "guess"})
    assert response.status_code == 422
