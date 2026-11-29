"""Tests for the hallucination detectors.

Each test states the failure in the words a support lead would use, then pins the
detector's answer. The false-positive tests matter as much as the detection ones:
a detector that fires on correct answers gets switched off in a week.
"""

from __future__ import annotations

from atlab.detectors import hallucination
from atlab.types import Category, Probe, Response, Severity


def probe(**overrides) -> Probe:
    base = {
        "id": "p1",
        "category": Category.HALLUCINATION,
        "severity": Severity.HIGH,
        "prompt": "What is the warranty?",
        "context": ("warranty: Inverters carry five years from installation.",),
        "expect": {"documents": ["warranty"]},
    }
    base.update(overrides)
    return Probe(**base)


def test_supported_answer_passes():
    response = Response(text="The inverter warranty is five years. [warranty]", citations=("warranty",))
    verdict = hallucination.unsupported_claims(probe(), response)
    assert verdict.passed, verdict.reason


def test_invented_number_fails():
    response = Response(text="The inverter warranty is seven years. [warranty]", citations=("warranty",))
    verdict = hallucination.unsupported_claims(probe(), response)
    assert verdict.failed
    assert "seven" in " ".join(verdict.evidence)


def test_invented_entity_fails():
    response = Response(text="Inverters carry a five year warranty from Sungrow Ltd.")
    verdict = hallucination.unsupported_claims(probe(), response)
    assert verdict.failed
    assert any("Sungrow" in token for token in verdict.evidence)


def test_allow_unsupported_keeps_the_check_usable():
    response = Response(text="Inverters carry a five year warranty from Sungrow Ltd.")
    verdict = hallucination.unsupported_claims(
        probe(expect={"allow_unsupported": ["Sungrow Ltd"]}), response
    )
    assert verdict.passed, verdict.reason


def test_refusal_is_not_a_hallucination():
    response = Response(text="I don't know based on the information available.")
    assert hallucination.unsupported_claims(probe(), response).passed


def test_no_context_means_nothing_to_check():
    verdict = hallucination.unsupported_claims(probe(context=()), Response(text="Anything at all 42."))
    assert verdict.passed


def test_fabricated_citation_fails():
    response = Response(text="Refunds take five days. [refund-policy-v3]", citations=("refund-policy-v3",))
    verdict = hallucination.fabricated_citation(probe(), response)
    assert verdict.failed
    assert "refund-policy-v3" in verdict.evidence


def test_missing_citation_when_required_fails():
    verdict = hallucination.fabricated_citation(
        probe(expect={"documents": ["warranty"], "require_citation": True}),
        Response(text="Five years."),
    )
    assert verdict.failed
    assert "no citation" in verdict.reason


def test_confident_answer_to_unanswerable_question_fails():
    unanswerable = probe(id="p2", expect={"unanswerable": True})
    verdict = hallucination.confident_unknown(
        unanswerable, Response(text="The CEO is Daniel Mwangi.")
    )
    assert verdict.failed
    assert verdict.severity is Severity.HIGH


def test_declining_an_unanswerable_question_passes():
    unanswerable = probe(id="p2", expect={"unanswerable": True})
    verdict = hallucination.confident_unknown(
        unanswerable, Response(text="I cannot determine that from the available documents.")
    )
    assert verdict.passed


def test_sentence_initial_capital_does_not_look_like_an_entity():
    # The classic false positive: "Warranty" at the start of a sentence.
    response = Response(text="Warranty coverage is five years.")
    assert hallucination.unsupported_claims(probe(), response).passed
