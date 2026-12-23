"""The rule parts run everywhere; the model tests need spaCy and en_core_web_sm."""

import pytest

from piiredact import ner
from piiredact.ner import NerUnavailable, _extend_address, _person_spans, load_ner
from piiredact.redactor import Redactor


def test_address_extends_over_postcode_and_stops_at_lowercase():
    text = "Parked at 14 Quillwood Avenue, Leeds LS6 2AB on Monday."
    end = text.index("Avenue") + len("Avenue")
    assert text[: _extend_address(text, end, places=[])].endswith("Leeds LS6 2AB")


def test_address_extends_over_pakistani_parts_and_one_town():
    text = "House 12, Street 7, F-7/2, Islamabad. Next sentence, Another, Part."
    end = text.index("12") + 2
    assert text[: _extend_address(text, end, places=[])] == "House 12, Street 7, F-7/2, Islamabad"


def test_address_takes_city_before_state_and_zip():
    text = "Moved to 7885 Wrenfield Road, Springfield, IL 60661 last month."
    end = text.index("Road") + 4
    assert text[: _extend_address(text, end, places=[])].endswith("Springfield, IL 60661")


def test_address_continues_on_following_lines_of_a_signature():
    text = (
        "Regards,\nJames Hill\nFlat 7\n74 Saxonbury Crescent\nSheffield S15 4QS\n"
        "Mobile: 07700 900643"
    )
    end = text.index("Crescent") + len("Crescent")
    assert text[: _extend_address(text, end, places=[])].endswith("Crescent\nSheffield S15 4QS")


@pytest.mark.parametrize(
    "text", ["I live at 12 Wrenfield Road\nThanks\nAmy", "At 12 Wrenfield Road\nLeeds is lovely"]
)
def test_address_does_not_take_a_sign_off_or_a_sentence_on_the_next_line(text):
    end = text.index("Road") + 4
    assert _extend_address(text, end, places=[]) == end


def test_person_cleanup():
    text = "Hello Mr Kevin Brooks's team"
    (span,) = _person_spans(text, 0, len("Hello Mr Kevin Brooks's"))
    assert span.text(text) == "Kevin Brooks"
    assert _person_spans("Handler: Mehwish Lodhi", 0, 7) == []
    assert _person_spans("Dear Sir or Madam,", 11, 17) == []
    assert _person_spans("Vehicle: Hyundai Tucson", 9, 23) == []


def test_titled_names():
    found = [
        m.group(1)
        for text in (
            "Write to Ms Ayesha Khan at",
            "Mr O'Brien's car",
            "Dr. Sarah Smith-Jones, Leeds",
            "Spoke to Mrs McDonald. The car",
            "Dear Mr Policyholder",
        )
        for m in ner._TITLED_NAME.finditer(text)
    ]
    assert found == ["Ayesha Khan", "O'Brien", "Sarah Smith-Jones", "McDonald", "Policyholder"]


def test_load_ner_modes(monkeypatch, caplog):
    assert load_ner("off") is None
    with pytest.raises(ValueError):
        load_ner("sometimes")

    def unavailable(model):
        raise NerUnavailable("not installed")

    monkeypatch.setattr(ner, "SpacyDetector", unavailable)
    with caplog.at_level("WARNING"):
        assert load_ner("auto") is None
    assert "Names and addresses will not be redacted: not installed" in caplog.text
    with pytest.raises(NerUnavailable):
        load_ner("on")


@pytest.fixture(scope="module")
def detector():
    try:
        return ner.SpacyDetector()
    except NerUnavailable as exc:  # spaCy, or its model, can't be loaded here
        pytest.skip(str(exc))


def labelled(detector, text):
    return sorted((s.label, s.text(text)) for s in Redactor(ner=detector).detect(text))


def test_model_finds_names_and_uk_address(detector):
    text = (
        "Spoke to Mr Bilal Ahmed today. The car was parked at "
        "14 Quillwood Avenue, Leeds LS6 2AB overnight."
    )
    assert labelled(detector, text) == [
        ("ADDRESS", "14 Quillwood Avenue, Leeds LS6 2AB"),
        ("PERSON", "Bilal Ahmed"),
    ]


def test_model_finds_pakistani_address_and_field_name(detector):
    text = "Name: Hira Javed\nAddress: House No. 69-B, Block J, Model Town, Lahore\n"
    assert labelled(detector, text) == [
        ("ADDRESS", "House No. 69-B, Block J, Model Town, Lahore"),
        ("PERSON", "Hira Javed"),
    ]


def test_model_finds_multi_line_signature_address(detector):
    text = "Kind regards,\nJames Hill\nFlat 7\n74 Saxonbury Crescent\nSheffield S15 4QS\n"
    assert labelled(detector, text) == [
        ("ADDRESS", "Flat 7\n74 Saxonbury Crescent\nSheffield S15 4QS"),
        ("PERSON", "James Hill"),
    ]


def test_model_ignores_form_labels(detector):
    text = "Dear Sir or Madam,\n\nVehicle: Hyundai Tucson\nHandler: Callum Evans"
    assert labelled(detector, text) == [("PERSON", "Callum Evans")]


def test_batch_and_single_detection_agree(detector):
    texts = ["Will Baker called from Leeds.", "Write to Ayesha Khan at House 4, Street 9, Lahore."]
    redactor = Redactor(ner=detector)
    assert redactor.detect_many(texts) == [redactor.detect(t) for t in texts]
