from piiredact.corpus import Document, generate
from piiredact.evaluate import Counts, evaluate, format_layer, score_layer
from piiredact.redactor import Redactor
from piiredact.spans import Span

TEXT = "Will Baker (wbaker@example.com) paid ref 4029 1187 3365 on 0301-0001234."
DOC = Document(
    id="d1",
    kind="email",
    region="UK",
    text=TEXT,
    entities=[
        Span(0, 10, "PERSON", "gold"),
        Span(12, 30, "EMAIL", "gold"),
        Span(59, 71, "PHONE", "gold"),
    ],
    traps=[Span(41, 55, "NUMBER", "trap")],
)


def test_counts_handle_empty_denominators():
    assert Counts().precision is None
    assert Counts(gold=4).recall == 0.0
    assert Counts(gold=4, pred=0).f1 is None
    assert Counts(gold=4, pred=2, tp=2).f1 == 2 * 1.0 * 0.5 / 1.5


def test_exact_and_overlap_matching():
    pred = [
        Span(5, 10, "PERSON"),  # partial name
        Span(12, 30, "EMAIL"),
        Span(41, 55, "PHONE"),  # redacted the trap
        Span(59, 71, "PHONE"),
    ]
    exact = score_layer("x", [DOC], [pred], match="exact")
    assert (exact.overall.gold, exact.overall.pred, exact.overall.tp) == (3, 4, 2)
    assert exact.per_label["PERSON"].tp == 0
    assert exact.word_names.gold == 1 and exact.word_names.tp == 0
    assert exact.trap_hits["NUMBER"] == 1 and exact.trap_totals["NUMBER"] == 1

    overlap = score_layer("x", [DOC], [pred], match="overlap")
    assert overlap.per_label["PERSON"].tp == 1
    assert overlap.word_names.tp == 1
    assert overlap.overall.tp == 3


def test_overlap_matching_is_one_to_one():
    pred = [Span(0, 4, "PERSON"), Span(5, 10, "PERSON")]
    result = score_layer("x", [DOC], [pred], match="overlap")
    assert result.per_label["PERSON"].tp == 1
    assert result.per_label["PERSON"].pred == 2


def test_evaluate_regex_layer_on_generated_docs():
    docs = generate(30, seed=11)
    result = evaluate("regex only", docs, Redactor())
    assert result.round_trip_ok == result.docs == 30
    assert result.per_label["EMAIL"].recall == 1.0
    assert result.per_label["PERSON"].pred == 0  # names need the spaCy layer
    report = format_layer(result)
    assert report.startswith("regex only")
    assert "round trip: 30 / 30 documents restored exactly" in report
    assert "PERSON" in report and "    -" in report  # precision undefined with no predictions
