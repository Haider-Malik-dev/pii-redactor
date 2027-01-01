import re

import pytest

from piiredact.redactor import Redactor, UnknownPlaceholderError, restore
from piiredact.spans import Span
from piiredact.vault import Vault
from tests.fakes import FixedDetector

URDU = {ord("0") + n: 0x06F0 + n for n in range(10)}
ARABIC = {ord("0") + n: 0x0660 + n for n in range(10)}
FULL_WIDTH = {ord("0") + n: 0xFF10 + n for n in range(10)}

EMAIL_TEXT = (
    "Claim CLM-25-004512 on policy MTR-2025-0048213.\n"
    "DOB: 14/03/1986. Mobile 0301-0001234, email bilal.ahmed@example.com.\n"
    "Please pay GB82 WEST 1234 5698 7654 32. Copy to bilal.ahmed@example.com."
)


def test_redact_replaces_each_value_with_a_typed_placeholder():
    result = Redactor().redact(EMAIL_TEXT)
    assert result.text == (
        "Claim [CLAIM_1] on policy [POLICY_1].\n"
        "DOB: [DOB_1]. Mobile [PHONE_1], email [EMAIL_1].\n"
        "Please pay [IBAN_1]. Copy to [EMAIL_1]."
    )
    assert [e.label for e in result.entities] == [
        "CLAIM",
        "POLICY",
        "DOB",
        "PHONE",
        "EMAIL",
        "IBAN",
        "EMAIL",
    ]
    assert len(result.vault) == 6


def test_entities_point_at_the_original_text():
    result = Redactor().redact(EMAIL_TEXT)
    for entity in result.entities:
        assert result.vault.value_of(entity.placeholder) == EMAIL_TEXT[entity.start : entity.end]


def test_restore_round_trip():
    result = Redactor().redact(EMAIL_TEXT)
    restored = restore(result.text, result.vault)
    assert restored.text == EMAIL_TEXT
    assert restored.unknown == []
    assert restored.missing == []


def test_shared_vault_keeps_placeholders_consistent_across_texts():
    redactor, vault = Redactor(), Vault()
    first = redactor.redact("Email a@example.com", vault)
    second = redactor.redact("Reply to b@example.com and a@example.com", vault)
    assert first.text == "Email [EMAIL_1]"
    assert second.text == "Reply to [EMAIL_2] and [EMAIL_1]"


@pytest.mark.parametrize(
    "variant",
    ["[EMAIL_1]", "[email_1]", "[EMAIL 1]", "[ EMAIL_1 ]", "\\[EMAIL\\_1\\]", "EMAIL_1"],
)
def test_restore_accepts_common_variants(variant):
    vault = Vault.from_dict({"[EMAIL_1]": "a@example.com"})
    assert restore(f"Sent to {variant}.", vault).text == "Sent to a@example.com."


def test_unknown_placeholder_is_kept_and_reported():
    vault = Vault.from_dict({"[EMAIL_1]": "a@example.com"})
    result = restore("Write to [EMAIL_1] or [EMAIL_7], cc [PERSON_2].", vault)
    assert result.text == "Write to a@example.com or [EMAIL_7], cc [PERSON_2]."
    assert result.unknown == ["[EMAIL_7]", "[PERSON_2]"]


def test_unknown_placeholder_can_be_removed_or_raise():
    vault = Vault.from_dict({"[EMAIL_1]": "a@example.com"})
    assert restore("Hi [PERSON_9].", vault, on_unknown="remove").text == "Hi ."
    with pytest.raises(UnknownPlaceholderError, match=r"\[PERSON_9\]"):
        restore("Hi [PERSON_9].", vault, on_unknown="raise")


def test_bare_unknown_token_is_left_alone_and_not_reported():
    vault = Vault.from_dict({"[EMAIL_1]": "a@example.com"})
    result = restore("Step CLAIM_3 in the workflow.", vault)
    assert result.text == "Step CLAIM_3 in the workflow."
    assert result.unknown == []


def test_dropped_placeholder_is_reported_as_missing():
    vault = Vault.from_dict({"[EMAIL_1]": "a@example.com", "[PHONE_1]": "0301-0001234"})
    result = restore("We'll email [EMAIL_1].", vault)
    assert result.missing == ["[PHONE_1]"]


def test_restored_values_are_not_scanned_again():
    vault = Vault.from_dict({"[PERSON_1]": "EMAIL_1 Holdings", "[EMAIL_1]": "a@example.com"})
    assert restore("[PERSON_1]", vault).text == "EMAIL_1 Holdings"


def test_placeholder_text_already_in_the_input_is_never_restored_to_a_value():
    text = "The form showed [EMAIL_1] instead of my address, which is a@example.com."
    result = Redactor().redact(text)
    assert result.text == "The form showed [EMAIL_1] instead of my address, which is [EMAIL_2]."
    restored = restore(result.text, result.vault)
    assert restored.text == text
    assert restored.unknown == ["[EMAIL_1]"]


def test_ner_layer_is_merged_and_loses_to_structured_matches():
    ner = FixedDetector("PERSON", "Bilal Ahmed", "bilal.ahmed")
    text = "Bilal Ahmed (bilal.ahmed@example.com) called."
    result = Redactor(ner=ner).redact(text)
    assert result.text == "[PERSON_1] ([EMAIL_1]) called."


def test_an_address_with_a_phone_number_in_it_is_still_redacted():
    text = "He lives at House 12, Street 7, 0301-0001234, Lahore."
    redactor = Redactor(ner=FixedDetector("ADDRESS", "House 12, Street 7, 0301-0001234, Lahore"))
    result = redactor.redact(text)
    assert result.text == "He lives at [ADDRESS_1], [PHONE_1], [ADDRESS_2]."
    assert restore(result.text, result.vault).text == text
    assert redactor.detect_many([text]) == [redactor.detect(text)]


@pytest.mark.parametrize(
    ("label", "number"),
    [
        ("PHONE", "0301-0001234".translate(URDU)),
        ("CNIC", "35202-0001234-5".translate(URDU)),
        ("DOB", "14/03/1986".translate(URDU)),
        ("CARD", "4111 1111 1111 1111".translate(ARABIC)),
        ("SSN", "219-09-9999".translate(FULL_WIDTH)),
    ],
)
def test_digits_of_other_alphabets(label, number):
    text = f"DOB {number}."
    result = Redactor().redact(text)
    assert (result.text, restore(result.text, result.vault).text) == (f"DOB [{label}_1].", text)


def test_different_numbers_in_other_digits_do_not_share_a_placeholder():
    first, second = "4111 1111 1111 1111", "5555 5555 5555 4444"
    text = f"{first.translate(URDU)} or {second.translate(URDU)}"
    result = Redactor().redact(f"{text}, that is {first}")
    assert result.text == "[CARD_1] or [CARD_2], that is [CARD_1]"
    assert result.vault.value_of("[CARD_2]") == second.translate(URDU)


def test_a_number_found_once_is_redacted_wherever_it_stands():
    text = "SSN 219099999, phone 2025550147. I said 219099999 and 2025550147, not 12190999991."
    result = Redactor().redact(text)
    assert result.text == (
        "SSN [SSN_1], phone [PHONE_1]. I said [SSN_1] and [PHONE_1], not 12190999991."
    )
    assert restore(result.text, result.vault).text == text


def test_a_number_from_an_earlier_text_needs_no_context():
    redactor = Redactor()
    vault = redactor.redact("SSN 219099999").vault
    again = redactor.redact(f"219099999 or {'219099999'.translate(URDU)}", vault)
    assert again.text == "[SSN_1] or [SSN_1]"
    assert redactor.redact("219099999").text == "219099999"


@pytest.mark.parametrize(
    ("label", "first", "again"),
    [
        ("SSN", "SSN 219-09-9999", ["219099999", "219 09 9999", "219.09.9999"]),
        ("SSN", "SSN 219099999", ["219-09-9999", "219 09 9999"]),
        ("CNIC", "CNIC 35202-0001234-5", ["3520200012345", "35202 0001234 5"]),
        ("PHONE", "Call (212) 555-0123", ["2125550123", "(212) 5550123", "212 5550123"]),
    ],
)
def test_a_number_is_found_again_in_another_spelling(label, first, again):
    filler = "The file was closed and sent to the archive in Leeds last week."
    text = f"{first}. {filler} " + f". {filler} ".join(again) + "."
    result = Redactor().redact(text)
    assert [e.placeholder for e in result.entities] == [f"[{label}_1]"] * (1 + len(again))
    assert not any(number in result.text for number in again)
    assert restore(result.text, result.vault).text.count(result.vault.value_of(f"[{label}_1]")) == (
        1 + len(again)
    )


def test_invisible_characters_share_a_placeholder_and_come_back():
    text = "Mail sara@example.com or sara@\u200bexample.com. SSN 219099999." + " " * 40
    text += "219\u200b-09-\u200b9999"
    result = Redactor().redact(text)
    assert result.text.split() == [
        "Mail",
        "[EMAIL_1]",
        "or",
        "[EMAIL_1].",
        "SSN",
        "[SSN_1].",
        "[SSN_1]",
    ]
    alone = Redactor().redact("sara@\u200bexample.com")
    assert restore(alone.text, alone.vault).text == "sara@\u200bexample.com"


def test_a_number_is_not_found_inside_a_longer_one():
    text = "SSN 219-09-9999, parcel 2190999991, 1219-09-9999 and 219-09-99990, total 219,099,999"
    assert len(Redactor().redact(text).entities) == 1


def test_the_date_of_an_accident_is_not_taken_for_a_repeated_birth_date():
    text = "Born last year and on 14/05/2025 he was in the car. Accident on 14/05/2025."
    assert Redactor().redact(text).text.endswith("Accident on 14/05/2025.")


def test_detect_many_matches_detect_for_detectors_without_batching():
    redactor = Redactor(ner=FixedDetector("PERSON", "Bilal Ahmed"))
    texts = ["Bilal Ahmed, DOB 14/03/1986.", "No personal data here.", EMAIL_TEXT]
    assert redactor.detect_many(texts) == [redactor.detect(t) for t in texts]


class LineDetector:
    """Finds whole lines, the way the name and address rules look for the end of one."""

    def detect(self, text):
        return [
            Span(*m.span(1), "PERSON", "ner") for m in re.finditer(r"(?m)^Name: (\w+) *$", text)
        ]


def test_windows_line_ends_look_like_any_other_to_the_detectors():
    text = "Name: Bilal\r\nDOB:\r\n14/03/1986\r\n"
    redactor = Redactor(ner=LineDetector())
    assert redactor.redact(text).text == "Name: [PERSON_1]\r\nDOB:\r\n[DOB_1]\r\n"
    assert redactor.detect_many([text]) == [redactor.detect(text)]


def test_redact_can_reuse_spans_from_detection():
    redactor = Redactor()
    spans = redactor.detect(EMAIL_TEXT)
    assert redactor.redact(EMAIL_TEXT, spans=spans).text == redactor.redact(EMAIL_TEXT).text
    assert redactor.redact(EMAIL_TEXT, spans=[]).text == EMAIL_TEXT
