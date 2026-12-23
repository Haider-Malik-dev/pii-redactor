import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from piiredact.llm import (
    PLACEHOLDER_NOTE,
    LLMError,
    RedactingClient,
    RefusalError,
    UnsupportedContentError,
)
from tests.fakes import FakeAnthropic, fake_reply

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
SECRETS = ["bilal.ahmed@example.com", "0301-0001234", "CLM-25-004512", "4111 1111 1111 1111"]
USER_TEXT = (
    "Hi, this is about claim CLM-25-004512. I was charged twice on card "
    "4111 1111 1111 1111. Call me on 0301-0001234 or email bilal.ahmed@example.com."
)


def test_nothing_sensitive_reaches_the_client():
    client = FakeAnthropic(fake_reply("Noted."))
    RedactingClient(client=client).create(
        [{"role": "user", "content": USER_TEXT}],
        system="You help with claims. Escalations go to bilal.ahmed@example.com.",
    )
    sent = json.dumps(client.calls[0])
    for secret in SECRETS:
        assert secret not in sent


def test_request_shape():
    client = FakeAnthropic(fake_reply("Noted."))
    reply = RedactingClient(client=client).create(
        [{"role": "user", "content": USER_TEXT}], system="You help with claims."
    )
    (call,) = client.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["max_tokens"] == 16_000
    assert call["messages"] == [
        {
            "role": "user",
            "content": "Hi, this is about claim [CLAIM_1]. I was charged twice on card "
            "[CARD_1]. Call me on [PHONE_1] or email [EMAIL_1].",
        }
    ]
    assert call["system"] == f"You help with claims.\n\n{PLACEHOLDER_NOTE}"
    assert reply.request == call
    for banned in ("temperature", "top_p", "top_k", "thinking", "tool_choice"):
        assert banned not in call


def test_reply_is_restored_and_gaps_are_reported():
    client = FakeAnthropic(fake_reply("I'll call [PHONE_1] and write to [EMAIL_3]."))
    reply = RedactingClient(client=client).create([{"role": "user", "content": USER_TEXT}])
    assert reply.text == "I'll call 0301-0001234 and write to [EMAIL_3]."
    assert reply.model_text == "I'll call [PHONE_1] and write to [EMAIL_3]."
    assert reply.unknown == ["[EMAIL_3]"]
    assert sorted(reply.missing) == ["[CARD_1]", "[CLAIM_1]", "[EMAIL_1]"]
    assert reply.stop_reason == "end_turn"


def test_one_vault_across_system_messages_and_blocks():
    client = FakeAnthropic(fake_reply("ok"))
    RedactingClient(client=client).create(
        [
            {"role": "user", "content": [{"type": "text", "text": "Mail a@example.com"}]},
            {"role": "assistant", "content": "Sent to a@example.com."},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "b@example.com"},
                    {"type": "text", "text": "Also a@example.com"},
                ],
            },
        ],
        system=[{"type": "text", "text": "Owner: b@example.com"}],
    )
    call = client.calls[0]
    assert call["messages"][0]["content"] == [{"type": "text", "text": "Mail [EMAIL_1]"}]
    assert call["messages"][1]["content"] == "Sent to [EMAIL_1]."
    assert call["messages"][2]["content"][0]["content"] == "[EMAIL_2]"
    assert call["messages"][2]["content"][1]["text"] == "Also [EMAIL_1]"
    assert call["system"][0] == {"type": "text", "text": "Owner: [EMAIL_2]"}
    assert call["system"][-1] == {"type": "text", "text": PLACEHOLDER_NOTE}


def test_literal_placeholder_in_a_later_message_does_not_collide():
    client = FakeAnthropic(fake_reply("[EMAIL_1] vs [EMAIL_2]"))
    reply = RedactingClient(client=client).create(
        [
            {"role": "user", "content": "My address is a@example.com."},
            {"role": "user", "content": "Your form showed [EMAIL_1] instead."},
        ]
    )
    assert client.calls[0]["messages"][0]["content"] == "My address is [EMAIL_2]."
    assert reply.text == "[EMAIL_1] vs a@example.com"


def test_no_note_when_nothing_was_redacted():
    client = FakeAnthropic(fake_reply("ok"))
    RedactingClient(client=client).create([{"role": "user", "content": "What is an excess?"}])
    assert "system" not in client.calls[0]


def test_extra_kwargs_are_passed_through():
    client = FakeAnthropic(fake_reply("ok"))
    RedactingClient(client=client, model="claude-sonnet-5-5").create(
        [{"role": "user", "content": "hi"}], output_config={"effort": "low"}
    )
    assert client.calls[0]["model"] == "claude-sonnet-5-5"
    assert client.calls[0]["output_config"] == {"effort": "low"}


def test_model_comes_from_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "claude-haiku-5-5")
    client = FakeAnthropic(fake_reply("ok"))
    RedactingClient(client=client).create([{"role": "user", "content": "hi"}])
    assert client.calls[0]["model"] == "claude-haiku-5-5"


def test_unsupported_block_raises_before_any_request():
    client = FakeAnthropic(fake_reply("ok"))
    image = {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
    with pytest.raises(UnsupportedContentError, match="image"):
        RedactingClient(client=client).create([{"role": "user", "content": [image]}])
    assert client.calls == []


def test_refusal_raises_with_explanation():
    details = SimpleNamespace(category="cyber", explanation="Declined for policy reasons.")
    client = FakeAnthropic(fake_reply("", stop_reason="refusal", stop_details=details))
    with pytest.raises(RefusalError, match="Declined for policy reasons"):
        RedactingClient(client=client).create([{"role": "user", "content": "hi"}])


def test_truncated_reply_is_returned_with_its_stop_reason():
    client = FakeAnthropic(fake_reply("Call [PHONE_1] to", stop_reason="max_tokens"))
    reply = RedactingClient(client=client).create([{"role": "user", "content": USER_TEXT}])
    assert reply.stop_reason == "max_tokens"
    assert reply.text == "Call 0301-0001234 to"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (anthropic.APIConnectionError(request=REQUEST), "Could not reach"),
        (
            anthropic.RateLimitError(
                "slow down", response=httpx2.Response(429, request=REQUEST), body=None
            ),
            "Rate limited",
        ),
        (
            anthropic.AuthenticationError(
                "bad key", response=httpx2.Response(401, request=REQUEST), body=None
            ),
            "rejected the credentials",
        ),
    ],
)
def test_sdk_errors_become_llm_errors(error, message):
    client = FakeAnthropic(error=error)
    with pytest.raises(LLMError, match=message):
        RedactingClient(client=client).create([{"role": "user", "content": "hi"}])


def test_missing_credentials_fail_early(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(
        anthropic, "Anthropic", lambda: SimpleNamespace(api_key=None, auth_token=None)
    )
    with pytest.raises(LLMError, match="No Anthropic credentials"):
        RedactingClient()
