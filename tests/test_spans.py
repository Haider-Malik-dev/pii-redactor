import pytest

from piiredact.spans import Span, resolve_overlaps

TEXT = "x" * 40


def test_span_rejects_empty_or_negative_ranges():
    with pytest.raises(ValueError):
        Span(5, 5, "EMAIL")
    with pytest.raises(ValueError):
        Span(-1, 3, "EMAIL")


def test_overlap_is_half_open():
    assert Span(0, 5, "PERSON").overlaps(Span(4, 8, "EMAIL"))
    assert not Span(0, 5, "PERSON").overlaps(Span(5, 8, "EMAIL"))


def test_structured_identifier_beats_ner_label():
    email = Span(10, 30, "EMAIL")
    person = Span(10, 21, "PERSON", source="ner")
    assert resolve_overlaps([person, email], TEXT) == [email]


def test_address_beats_a_name_inside_it():
    address = Span(0, 30, "ADDRESS", source="ner")
    person = Span(3, 13, "PERSON", source="ner")
    assert resolve_overlaps([person, address], TEXT) == [address]


def test_an_address_is_kept_around_a_number_inside_it():
    text = "14 Quillwood Avenue, 020 7946 0123, London"
    phone = Span(21, 34, "PHONE")
    address = Span(0, len(text), "ADDRESS", source="ner")
    person = Span(3, 19, "PERSON", source="ner")
    spans = resolve_overlaps([person, phone, address], text)
    assert [(s.label, s.text(text)) for s in spans] == [
        ("ADDRESS", "14 Quillwood Avenue"),
        ("PHONE", "020 7946 0123"),
        ("ADDRESS", "London"),
    ]


def test_nothing_is_left_of_an_address_but_punctuation():
    text = "(House 12)."
    policy, address = Span(1, 9, "POLICY"), Span(0, 11, "ADDRESS", source="ner")
    assert resolve_overlaps([address, policy], text) == [policy]


def test_two_overlapping_addresses_stay_one():
    text = "Flat 3, 14 Quillwood Avenue, London"
    long, short = Span(0, 27, "ADDRESS", "ner"), Span(8, 35, "ADDRESS", "ner")
    assert resolve_overlaps([short, long], text) == [long]


def test_same_priority_prefers_the_longer_span_and_keeps_disjoint_ones():
    short = Span(0, 5, "PERSON")
    long = Span(0, 11, "PERSON")
    other = Span(20, 25, "PHONE")
    assert resolve_overlaps([short, other, long], TEXT) == [long, other]
