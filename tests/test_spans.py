import pytest

from piiredact.spans import Span, resolve_overlaps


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
    assert resolve_overlaps([person, email]) == [email]


def test_address_beats_a_name_inside_it():
    address = Span(0, 30, "ADDRESS", source="ner")
    person = Span(3, 13, "PERSON", source="ner")
    assert resolve_overlaps([person, address]) == [address]


def test_same_priority_prefers_the_longer_span_and_keeps_disjoint_ones():
    short = Span(0, 5, "PERSON")
    long = Span(0, 11, "PERSON")
    other = Span(20, 25, "PHONE")
    assert resolve_overlaps([short, other, long]) == [long, other]
