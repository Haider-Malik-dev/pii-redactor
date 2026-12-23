import re
from collections import Counter
from itertools import pairwise

import pytest

from piiredact.checksums import iban_valid
from piiredact.corpus import (
    REGISTRY_IBANS,
    TEST_CARDS,
    TRAP_KINDS,
    generate,
    is_common_word_name,
    load_jsonl,
    save_jsonl,
)
from piiredact.spans import LABELS


@pytest.fixture(scope="module")
def docs():
    return generate()


def test_same_seed_same_corpus():
    first = [d.to_json() for d in generate(25, seed=3)]
    second = [d.to_json() for d in generate(25, seed=3)]
    assert first == second
    assert first != [d.to_json() for d in generate(25, seed=4)]


def test_default_size_and_every_label_present(docs):
    assert len(docs) == 300
    labels = Counter(s.label for d in docs for s in d.entities)
    assert set(labels) == set(LABELS)
    assert min(labels.values()) >= 40


def test_gold_spans_are_in_bounds_and_disjoint(docs):
    for doc in docs:
        spans = sorted(doc.entities + doc.traps)
        for span in spans:
            assert 0 <= span.start < span.end <= len(doc.text)
            assert span.text(doc.text).strip() == span.text(doc.text)
        for a, b in pairwise(spans):
            assert not a.overlaps(b), (doc.id, a, b)


def test_every_kind_of_hard_case_is_present(docs):
    traps = Counter(t.label for d in docs for t in d.traps)
    assert set(traps) == set(TRAP_KINDS)
    names = [s.text(d.text) for d in docs for s in d.entities if s.label == "PERSON"]
    assert len(names) > 300
    assert sum(map(is_common_word_name, names)) > 50


_FICTIONAL_PHONE = re.compile(
    r"07700 ?900\d{3}|\+44 7700 900\d{3}|020 7946 0\d{3}|0113 496 0\d{3}"
    r"|\+44 \(0\)161 496 0\d{3}"  # UK: Ofcom drama ranges
    r"|\(\d{3}\) 555-01\d\d|\d{3}[-.]555[-.]01\d\d|\+1 \d{3} 555 01\d\d"  # US: 555-01xx
    r"|(?:\+92 3\d\d |03\d\d[- ]?)000\d{4}|042-3000\d{4}|051-300\d{4}"  # PK: 000 block
)


def test_values_come_from_fictional_or_test_ranges(docs):
    for doc in docs:
        for span in doc.entities:
            value = span.text(doc.text)
            if span.label == "PHONE":
                assert _FICTIONAL_PHONE.fullmatch(value), value
            elif span.label == "CARD":
                assert re.sub(r"\D", "", value) in TEST_CARDS, value
            elif span.label == "EMAIL":
                assert re.search(r"@(?:mail\.)?example\.(?:com|org|net)$", value), value
            elif span.label == "IBAN":
                compact = value.replace(" ", "")
                assert iban_valid(compact), value
                assert compact in REGISTRY_IBANS or compact[4:8] == "ZZZZ", value


def test_jsonl_round_trip(tmp_path, docs):
    path = tmp_path / "corpus.jsonl"
    save_jsonl(docs[:10], path)
    loaded = load_jsonl(path)
    assert [d.to_json() for d in loaded] == [d.to_json() for d in docs[:10]]
