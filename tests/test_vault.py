import pytest

from piiredact.vault import Vault, VaultError


def test_same_value_same_placeholder_and_numbering_per_label():
    vault = Vault()
    assert vault.placeholder_for("EMAIL", "a@example.com") == "[EMAIL_1]"
    assert vault.placeholder_for("PHONE", "0301-0001234") == "[PHONE_1]"
    assert vault.placeholder_for("EMAIL", "b@example.com") == "[EMAIL_2]"
    assert vault.placeholder_for("EMAIL", "a@example.com") == "[EMAIL_1]"
    assert len(vault) == 3


def test_formatting_differences_share_a_placeholder_and_keep_the_first_form():
    vault = Vault()
    assert vault.placeholder_for("PHONE", "0301-0001234") == "[PHONE_1]"
    assert vault.placeholder_for("PHONE", "0301 0001234") == "[PHONE_1]"
    assert vault.placeholder_for("PERSON", "Ayesha  Khan") == "[PERSON_1]"
    assert vault.placeholder_for("PERSON", "ayesha khan") == "[PERSON_1]"
    assert vault.value_of("[PHONE_1]") == "0301-0001234"
    assert vault.value_of("[PERSON_1]") == "Ayesha  Khan"


def test_reserved_placeholders_are_skipped():
    vault = Vault()
    vault.reserve_in("A customer typed [EMAIL_1] and [email 2] into the form.")
    assert vault.placeholder_for("EMAIL", "a@example.com") == "[EMAIL_3]"


def test_reserving_an_assigned_placeholder_raises():
    vault = Vault()
    vault.placeholder_for("EMAIL", "a@example.com")
    with pytest.raises(VaultError, match="already assigned"):
        vault.reserve_in("literal [EMAIL_1]")


def test_round_trip_through_dict_continues_numbering():
    vault = Vault()
    vault.placeholder_for("EMAIL", "a@example.com")
    vault.placeholder_for("EMAIL", "b@example.com")
    copy = Vault.from_dict(vault.to_dict())
    assert copy.to_dict() == vault.to_dict()
    assert copy.placeholder_for("EMAIL", "b@example.com") == "[EMAIL_2]"
    assert copy.placeholder_for("EMAIL", "c@example.com") == "[EMAIL_3]"


@pytest.mark.parametrize("key", ["EMAIL_1", "[EMAIL_0]", "[FOO_1]", "[email_1]"])
def test_from_dict_rejects_malformed_placeholders(key):
    with pytest.raises(VaultError):
        Vault.from_dict({key: "x"})


def test_unknown_label_raises():
    with pytest.raises(VaultError):
        Vault().placeholder_for("PASSPORT", "X123")
