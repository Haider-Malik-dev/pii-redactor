import time

import pytest

from piiredact.config import DetectorConfig
from piiredact.detectors import (
    RegexLayer,
    find_cards,
    find_cnics,
    find_dobs,
    find_emails,
    find_ibans,
    find_phones,
    find_ssns,
)
from piiredact.spans import resolve_overlaps


def texts(text, spans):
    return [s.text(text) for s in spans]


def test_email():
    text = "Write to ayesha.siddiqui82@example.com, or claims@crescent-mutual.example."
    assert texts(text, find_emails(text)) == [
        "ayesha.siddiqui82@example.com",
        "claims@crescent-mutual.example",
    ]


@pytest.mark.parametrize(
    "address",
    [
        "siobhan.o'brien@example.com",
        "siobhan.o\u2019brien@example.com",  # the apostrophe a word processor puts in
        "jos\u00e9.garcia@example.com",
        "jose\u0301.garcia@example.com",  # e and a separate accent, as in many PDFs
        "m\u00fcller@b\u00fccher.example",
        "\u0639\u0627\u0626\u0634\u06c1@example.com",
        "\u0930\u0940\u0928\u093e@example.com",  # Hindi, where vowels are marks
        "sara_k+claims@example.com",
        "sara@xn--bcher-kva.example",
    ],
)
def test_email_is_found_whole(address):
    text = f"Write to {address}, please."
    assert texts(text, find_emails(text)) == [address]


@pytest.mark.parametrize(
    "text",
    [
        "_sara@example.com_",
        "**sara@example.com**",
        "'sara@example.com'",
        "Email -sara@example.com",
        "mailto:sara@example.com?subject=claim",
        "sara@example.com-Mobile",
        "Email:sara@example.com\u5bc4\u4fe1",
    ],
)
def test_email_next_to_other_marks(text):
    assert texts(text, find_emails(text)) == ["sara@example.com"]


@pytest.mark.parametrize(
    "text",
    ["Follow @sara.example on the forum", "Paid 2 @ 14.50 each", "v2@1.4.0", "'@example.com"],
)
def test_an_at_sign_alone_is_not_an_email(text):
    assert find_emails(text) == []


def test_long_runs_do_not_stall_the_email_search():
    started = time.perf_counter()
    assert find_emails("a.-" * 60_000 + " " + "@a.b" * 40_000) == []
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize(
    "number",
    [
        # Pakistan
        "+92 301 0001234",
        "0301-0001234",
        "03010001234",
        "042-30001234",
        "051-3001234",
        "055-3001234",
        "(071) 3001234",
        "0992 300123",
        "+92 55 3001234",
        # UK (Ofcom drama ranges)
        "07700 900123",
        "+44 7700 900123",
        "020 7946 0123",
        "0113 496 0123",
        "+44 (0)161 496 0123",
        # North America (555-01xx)
        "(202) 555-0147",
        "202-555-0147",
        "202.555.0147",
        "+1 202 555 0147",
        "1-202-555-0147",
    ],
)
def test_phone_formats(number):
    text = f"You can reach me on {number} after 5pm."
    assert texts(text, find_phones(text)) == [number]


@pytest.mark.parametrize(
    "text",
    [
        "Transaction reference 4029 1187 3365 was paid on Monday.",
        "See invoice no. 2025 0347 18 for the windscreen.",
        "The handset IMEI is 356938035643809.",
        "Our account number is 0123456789.",
        "Quote ref 2025550147 when you write.",
        "The loss happened on 2025-03-14.",
        "Sort code 20-45-77.",
        "Bare digits 2025550147 with no phone word.",
        "The excess is 250 and the premium 1200.",
        "Printed as 3704 0044 0532 0130 00 on the card.",
    ],
)
def test_phone_lookalikes_are_ignored(text):
    assert find_phones(text) == []


@pytest.mark.parametrize("cue", ["Account holder", "Order", "Ref", "Invoice contact"])
@pytest.mark.parametrize("number", ["+44 7700 900123", "+92 301 0001234", "+1 202 555 0147"])
def test_a_plus_sign_makes_it_a_phone_whatever_comes_before(cue, number):
    text = f"{cue} {number}"
    assert texts(text, find_phones(text)) == [number]


@pytest.mark.parametrize(
    "number",
    [
        "+971 50 000 1234",
        "+966500001234",
        "+91 98765 00000",
        "+353 1 200 0000",
        "+49 (0)30 23125 000",
        "+7 (495) 000-12-34",
        "+255 700 000 123",
        "923010001234",
        "92 301 0001234",
        "447700900123",
    ],
)
def test_country_codes(number):
    text = f"Write to {number}, or https://wa.me/{number}?text=hi."
    assert texts(text, find_phones(text)) == [number, number]


@pytest.mark.parametrize(
    "text",
    [
        "Accident at +33.6844202, +73.0479123.",
        "Between +25.00 - 30.00 degrees.",
        "Paid +2500000 in total.",
        "Batch 0049 1187 3365 was shipped.",
        "Printed as 9230 0123 4567 on the slip.",
        "Order 923010001234 has arrived.",
        "Sent at 10:15 UTC+0500 20251230.",
        "There is no country +999 1234 5678.",
    ],
)
def test_other_figures_are_not_foreign_phones(text):
    assert find_phones(text) == []


def test_a_year_after_a_foreign_number_is_left_alone():
    text = "Called +971 50 000 1234 2025"
    assert texts(text, find_phones(text)) == ["+971 50 000 1234"]


def test_two_zeros_and_a_country_code_need_a_phone_word():
    text = "Batch 00971500001234, tel 00971500001234."
    assert [s.start for s in find_phones(text)] == [text.rindex("00971500001234")]


def test_ten_digits_of_a_small_landline_need_a_phone_word():
    text = "Batch 0553001234 was shipped, tel 0553001234."
    assert [s.start for s in find_phones(text)] == [text.rindex("0553001234")]


def test_bare_ten_digits_count_with_a_phone_word():
    text = "Please call me on 2025550147."
    assert texts(text, find_phones(text)) == ["2025550147"]


def test_phone_recovered_from_a_greedy_candidate():
    text = "Seen on 14 0300 1234567 by the driver."
    assert texts(text, find_phones(text)) == ["0300 1234567"]


@pytest.mark.parametrize(
    "text",
    [
        "Mobile 07700 900123 07700 900456",
        "Mobile 07700 900123/07700 900456",
        "Mobile 07700 900123 / 07700 900456",
        "Mobile 07700 900123 - 07700 900456",
        "Mobile 07700 900123-07700 900456.",
    ],
)
def test_two_phones_in_a_row_are_both_found(text):
    assert texts(text, find_phones(text)) == ["07700 900123", "07700 900456"]


@pytest.mark.parametrize(
    "number",
    [
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "4111.1111.1111.1111",
        "4111111111111111",
        "3782 822463 10005",
    ],
)
def test_cards(number):
    text = f"I paid with {number} yesterday."
    assert texts(text, find_cards(text)) == [number]


@pytest.mark.parametrize(
    "number",
    [
        "4111 1111 1111 1112",  # fails Luhn
        "4111 1111-1111 1111",  # mixed separators
        "1234 5678 9012 3452",  # no card network starts with 1
        "41111 11111 11111 1",  # odd grouping
    ],
)
def test_card_lookalikes_are_ignored(number):
    assert find_cards(f"Payment reference {number}.") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Card 4111 1111 1111 1111 12/27, CVV 123", ["4111 1111 1111 1111"]),
        ("Card 4111111111111111 12/27", ["4111111111111111"]),
        ("Card 4111-1111-1111-1111 12/27", ["4111-1111-1111-1111"]),
        ("Took 1250 4111 1111 1111 1111 today", ["4111 1111 1111 1111"]),
        (
            "Cards 4111 1111 1111 1111 5555 5555 5555 4444",
            ["4111 1111 1111 1111", "5555 5555 5555 4444"],
        ),
    ],
)
def test_cards_next_to_other_digits(text, expected):
    assert texts(text, find_cards(text)) == expected


def test_imei_with_a_valid_luhn_digit_is_not_a_card():
    # 4111111111111111 itself would pass, but not after "IMEI".
    assert find_cards("Handset IMEI 4111111111111111 reported stolen.") == []


def test_unbroken_13_digits_after_cnic_is_not_a_card():
    # 4000000000006 passes Luhn, but here it is an identity card number.
    assert find_cards("CNIC 4000000000006") == []


def test_iban_grouped_and_compact():
    text = "Pay GB82 WEST 1234 5698 7654 32 or DE89370400440532013000."
    assert texts(text, find_ibans(text)) == [
        "GB82 WEST 1234 5698 7654 32",
        "DE89370400440532013000",
    ]


def test_iban_is_cut_at_the_country_length():
    text = "IBAN GB82 WEST 1234 5698 7654 32 TODAY"
    assert texts(text, find_ibans(text)) == ["GB82 WEST 1234 5698 7654 32"]


@pytest.mark.parametrize(
    "iban",
    [
        "gb82 west 1234 5698 7654 32",
        "Gb82West12345698765432",
        "GB82-WEST-1234-5698-7654-32",
        "de89370400440532013000",
    ],
)
def test_iban_in_lower_case_or_with_hyphens(iban):
    text = f"My iban is {iban}, thanks."
    assert texts(text, find_ibans(text)) == [iban]


@pytest.mark.parametrize("between", [" ", "  ", " / ", ", ", "\n", " and "])
def test_two_ibans_in_a_row_are_both_found(between):
    first, second = "GB82 WEST 1234 5698 7654 32", "DE89 3704 0044 0532 0130 00"
    text = f"Old and new: {first}{between}{second}"
    assert texts(text, find_ibans(text)) == [first, second]


def test_iban_after_something_shaped_like_one():
    text = "Ref AT12 3456 7890 GB82 WEST 1234 5698 7654 32"
    assert texts(text, find_ibans(text)) == ["GB82 WEST 1234 5698 7654 32"]


def test_iban_with_bad_check_digits_is_ignored():
    assert find_ibans("IBAN GB28 WEST 1234 5698 7654 32") == []


def test_ssn():
    text = "SSN 123-45-6789; spouse's SSN: 234 56 7890.\nOrder 345678901."
    assert texts(text, find_ssns(text)) == ["123-45-6789", "234 56 7890"]


def test_ssn_with_dots_needs_the_word():
    text = "SSN: 219.09.9999"
    assert texts(text, find_ssns(text)) == ["219.09.9999"]
    assert find_ssns("Part 219.09.9999") == []


def test_invalid_ssn_area_is_ignored():
    assert find_ssns("SSN 000-12-3456 and 666-12-3456") == []


def test_cnic():
    text = "CNIC 35202-1234567-1. NIC 3520212345673.\nOrder 4210112345671."
    assert texts(text, find_cnics(text)) == ["35202-1234567-1", "3520212345673"]


@pytest.mark.parametrize("number", ["35202 0001234 5", "35202 0001234-5"])
def test_spaced_cnic_needs_the_word(number):
    text = f"CNIC no. {number}"
    assert texts(text, find_cnics(text)) == [number]
    assert find_cnics(f"Batch {number}") == []


def test_cnic_with_bad_province_is_ignored():
    assert find_cnics("CNIC 85202-1234567-1") == []


def test_policy_and_claim_defaults_ignore_case():
    text = "Policy MTR-2025-0048213, claim clm-25-004512, broker ref BRK-88213."
    spans = RegexLayer().detect(text)
    assert sorted((s.label, s.text(text)) for s in spans) == [
        ("CLAIM", "clm-25-004512"),
        ("POLICY", "MTR-2025-0048213"),
    ]


@pytest.mark.parametrize(
    ("label", "number"),
    [
        ("PHONE", "+44\u00a07700\u00a0900123"),
        ("PHONE", "0301\u20110001234"),
        ("PHONE", "0301\u20130001234"),
        ("CARD", "4111\u00a01111\u00a01111\u00a01111"),
        ("CARD", "4111\u202f1111\u202f1111\u202f1111"),
        ("IBAN", "GB82\u00a0WEST\u00a01234\u00a05698\u00a07654\u00a032"),
        ("CNIC", "35202\u20130001234\u20135"),
        ("DOB", "14\u201303\u20131986"),
        ("POLICY", "MTR\u20112025\u20110048213"),
    ],
)
def test_typographic_spaces_and_hyphens(label, number):
    text = f"DOB, contact and payment: {number}."
    assert [(s.label, s.text(text)) for s in RegexLayer().detect(text)] == [(label, number)]


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("EMAIL", "sara@\u200bexample.com"),
        ("EMAIL", "sara.kh\u00adan@example.com"),
        ("PHONE", "0301\u200c0001234"),
        ("CARD", "4111\u200b1111\u200b1111\u200b1111"),
        ("IBAN", "GB82\u2060WEST12345698765432"),
        ("CNIC", "35202-\ufeff0001234-5"),
        ("CLAIM", "CLM-25-\u200b004512"),
        ("DOB", "14/\u200b03/1986"),
    ],
)
def test_invisible_characters_inside_a_value(label, value):
    text = f"DOB, contact\u200b and payment: \u202a{value}\u202c."
    spans = resolve_overlaps(RegexLayer().detect(text), text)
    assert [(s.label, s.text(text)) for s in spans] == [(label, value)]


def test_an_invisible_character_still_keeps_two_words_apart():
    # "call0301-0001234today" has no number in it, so the text has to be read as it is as well.
    text = "call\u200b0301-0001234\u200btoday"
    spans = resolve_overlaps(RegexLayer().detect(text), text)
    assert [(s.label, s.text(text)) for s in spans] == [("PHONE", "0301-0001234")]


def test_dash_before_a_number_is_punctuation():
    text = "Mobile \u20130301-0001234, or office\u2013020 7946 0123."
    assert texts(text, RegexLayer().detect(text)) == ["0301-0001234", "020 7946 0123"]


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ('"phone_number": "2125550123"', "PHONE"),
        ('"mobileNumber": "2125550123"', "PHONE"),
        ("homePhone=2125550123", "PHONE"),
        ("phone2: 2125550123", "PHONE"),
        ("customer_ssn: 219099999", "SSN"),
        ("social-security-number 219099999", "SSN"),
        ("socialSecurityNumber: 219099999", "SSN"),
        ('"customer_cnic": "3520200012345"', "CNIC"),
        ("cnicNumber: 3520200012345", "CNIC"),
        ("CNICNumber: 3520200012345", "CNIC"),
        ("national_id,3520200012345", "CNIC"),
        ('{"dateOfBirth": "1986-03-14"}', "DOB"),
        ('{"DateOfBirth": "14/03/1986"}', "DOB"),
        ("customer_dob=1986-03-14", "DOB"),
        ("customerDob=14031986", "DOB"),
        ("date_of_birth_1: 14/03/1986", "DOB"),
    ],
)
def test_labels_written_as_field_names(text, label):
    assert [s.label for s in RegexLayer().detect(text)] == [label]


@pytest.mark.parametrize(
    ("text", "label", "value"),
    [
        ("شناختی کارڈ نمبر: 3520200012345", "CNIC", "3520200012345"),
        ("شناختی کارڈ نمبر ۳۵۲۰۲ ۰۰۰۱۲۳۴ ۵ ہے۔", "CNIC", "۳۵۲۰۲ ۰۰۰۱۲۳۴ ۵"),
        ("شناختي كارڈ: 3520200012345", "CNIC", "3520200012345"),  # an Arabic keyboard
        ("فون نمبر 0553001234 پر", "PHONE", "0553001234"),
        ("موبائل: 2125550123", "PHONE", "2125550123"),
        ("تاریخ پیدائش: 14/03/1986", "DOB", "14/03/1986"),
        ("تاریخِ پیدائش ۱۴ مارچ ۱۹۸۶ء، لاہور", "DOB", "۱۴ مارچ ۱۹۸۶"),
        ("DOB: ۱۴ مئی ۱۹۸۶", "DOB", "۱۴ مئی ۱۹۸۶"),
    ],
)
def test_urdu_labels_and_months(text, label, value):
    spans = RegexLayer().detect(text)
    assert [(s.label, s.text(text)) for s in spans] == [(label, value)]


@pytest.mark.parametrize(
    "text",
    [
        "حادثہ ۱۴ مارچ ۲۰۲۵ء کو ہوا۔",
        "تاریخ پیدائش فارم پر ہے۔ حادثہ 14/03/2025 کو ہوا۔",
        "آرڈر 3520200012345",
    ],
)
def test_urdu_text_without_personal_data(text):
    assert RegexLayer().detect(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "phonetics 2125550123",
        "recalled 2125550123",
        "clinical 3520200012345",
        "newborn 14/05/2025",
        "stubbornOn 14/05/2025",
    ],
)
def test_words_that_only_contain_a_label(text):
    assert RegexLayer().detect(text) == []


def test_custom_reference_patterns():
    layer = RegexLayer(DetectorConfig(policy_patterns=(r"\bZX\d{5}\b",), claim_patterns=()))
    text = "Policy ZX12345, claim CLM-25-004512."
    assert [(s.label, s.text(text)) for s in layer.detect(text)] == [("POLICY", "ZX12345")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DOB: 14/03/1986", ["14/03/1986"]),
        ("D.O.B. 14/03/1986", ["14/03/1986"]),
        ("Date of birth 3 March 1979.", ["3 March 1979"]),
        ("She was born on March 3, 1979 in Leeds.", ["March 3, 1979"]),
        ("Birth date 1979-03-03", ["1979-03-03"]),
        ("Ayesha, 14/03/1986 (DOB), called.", ["14/03/1986"]),
        ("DOB 02/03/1981, loss date 04/05/2025", ["02/03/1981"]),
        ("DOB 14/03/86, loss date 04/05/25", ["14/03/86"]),
        ("DOB:\n14/03/1986\nMobile:", ["14/03/1986"]),
        ("Date of birth\r\n\r\n  14 March 1986", ["14 March 1986"]),
        ("My son was born on\n14/03/1986 in Leeds.", ["14/03/1986"]),
        ("DOB: 14.3.86.", ["14.3.86"]),
        ("DOB 14 Mar 86", ["14 Mar 86"]),
        ("DOB: 14-Mar-1986", ["14-Mar-1986"]),
        ("DOB: 14-MAR-86", ["14-MAR-86"]),
        ('{"date_of_birth": "1986-03-14"}', ["1986-03-14"]),
        ("Date-of-birth: 14/03/1986", ["14/03/1986"]),
        ("DOB: 1986/03/14", ["1986/03/14"]),
        ("DOB 1986.03.14.", ["1986.03.14"]),
        ("DOB: 14 / 03 / 1986", ["14 / 03 / 1986"]),
        ("DOB 14 03 1986, loss date 04 05 2025", ["14 03 1986"]),
        ("DOB: 14031986", ["14031986"]),
        ('"dob":"19860314"', ["19860314"]),
        ("DOB: 14Mar1986", ["14Mar1986"]),
        ("born 14 March '86 in Leeds", ["14 March '86"]),
        ('"date_of_birth": "1986-03-14T00:00:00Z"', ["1986-03-14"]),
    ],
)
def test_dob_with_cue(text, expected):
    assert texts(text, find_dobs(text, window=40)) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The incident happened on 14/03/2025.",
        "Your policy renews on 1 April 2026.",
        "She was born in Lahore. On 03/11/2025 the car was stolen.",
        "Repair costs borne by the policyholder on 12/06/2025 will be refunded.",
        "DOB is on the form we sent you last month, and we spoke on 03/11/2025.",
        "DOB 45/45/1986",
        "DOB 45/45/86",
        "DOB 1986/14/45",
        "DOB: 45451986",
        "DOB on file, batch 14031986",
        "The incident happened on 14/03/25, and again on 14-Mar-25.",
        "DOB on file. Sort code 20-04-77.",
        "DOB: on file\n14/03/2025 collision on the M62",
        "This is where she was born.\n14/03/2025 collision on the M62",
    ],
)
def test_dates_that_are_not_dobs(text):
    assert find_dobs(text, window=40) == []
