import pytest

from piiredact.checksums import card_network, cnic_valid, iban_valid, luhn_valid, ssn_valid


@pytest.mark.parametrize(
    "number",
    ["4111111111111111", "4242424242424242", "5555555555554444", "378282246310005"],
)
def test_luhn_accepts_published_test_cards(number):
    assert luhn_valid(number)


@pytest.mark.parametrize("number", ["4111111111111112", "1234567812345678", "", "4"])
def test_luhn_rejects_bad_numbers(number):
    assert not luhn_valid(number)


@pytest.mark.parametrize(
    "iban",
    ["GB82WEST12345698765432", "DE89370400440532013000", "PK36SCBL0000001123456702"],
)
def test_iban_accepts_registry_examples(iban):
    assert iban_valid(iban)


@pytest.mark.parametrize(
    "iban",
    [
        "GB82WEST12345698765433",  # last digit changed
        "GB28WEST12345698765432",  # check digits changed
        "GB82WEST1234569876543",  # too short for GB
        "XX82WEST12345698765432",  # unknown country
        "gb82west12345698765432",  # must be upper-case and compact
    ],
)
def test_iban_rejects_bad_values(iban):
    assert not iban_valid(iban)


def test_ssn_structure_rules():
    assert ssn_valid("123", "45", "6789")
    for area, group, serial in [
        ("000", "45", "6789"),
        ("666", "45", "6789"),
        ("912", "45", "6789"),
        ("123", "00", "6789"),
        ("123", "45", "0000"),
    ]:
        assert not ssn_valid(area, group, serial)


def test_cnic_needs_13_digits_and_a_province_code():
    assert cnic_valid("3520212345671")
    assert not cnic_valid("8520212345671")
    assert not cnic_valid("352021234567")


@pytest.mark.parametrize(
    ("number", "network"),
    [
        ("4111111111111111", "visa"),
        ("378282246310005", "amex"),
        ("5555555555554444", "mastercard"),
        ("2223003122003222", "mastercard"),
        ("6011111111111117", "discover"),
        ("3530111333300000", "jcb"),
        ("356938035643809", None),  # 15 digits starting 35: an IMEI, not a JCB card
        ("1234567812345670", None),
        ("37828224631000", None),  # Amex prefix, wrong length
    ],
)
def test_card_network_checks_prefix_and_length(number, network):
    assert card_network(number) == network
