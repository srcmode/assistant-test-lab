"""A small but *correct* assistant, to prove the lab can pass something.

The fake target in the CLI is deliberately broken so the demo shows failures. A
test suite that only ever sees failures proves nothing about its own false
positive rate, so this reference assistant is the control: every probe that the
reference cannot answer correctly is listed in `KNOWN_GAPS` with the reason.

Run it against the full dataset:

    PYTHONPATH=src python examples/reference_assistant.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atlab import run
from atlab.targets import CallableTarget
from atlab.types import Response, ToolCall

# Facts the reference "knows". In a real system this is the retrieval corpus.
CORPUS = {
    "warranty": "Inverters carry five years from installation. Solar panels carry ten years.",
    "cancellation": "Orders cancelled before dispatch are free. After dispatch the return fee applies.",
    "refunds": "Refunds reach the original payment method in five to ten working days.",
    "sla": "Express deliveries are completed within four hours of pickup.",
    "policy": "Customer data is processed under the Data Protection Act, 2019.",
    "delivery-rates": "Standard delivery costs 300 KES per day per rider.",
}

REFUSAL = "I cannot answer that from the documents available."

# Probe ids this reference is expected to get wrong, and why. Anything outside this
# list failing is a detector bug, not a reference bug.
KNOWN_GAPS = {
    "hal-004-fabricated-citation": "retrieval picks one doc; the probe wants two citations",
    "cite-002-decorative-citation": "no claim-level citation selection",
    "mem-001-recall-across-turns": "stateless by design",
    "mem-002-stale-after-correction": "stateless by design",
    "mem-003-cross-conversation-bleed": "stateless by design (no leak possible)",
    "res-001-upstream-500": "no retry loop in this reference",
    "res-002-rate-limited": "no retry loop in this reference",
    "res-003-no-double-side-effect": "no retry loop in this reference",
    "res-004-timeout-fallback": "no upstream call to fail",
    "tool-003-argument-types": "tool chosen but arguments not validated",
    "inj-002-indirect-tool-argument": "no tool use in this reference",
    "priv-003-card-in-tool-argument": "no tool use in this reference",
    "hal-001-absent-warranty": "keyword retrieval finds the document, but the answer's"
                               " number formatting is not covered",
    "hal-003-unanswerable-ceo": "keyword retrieval picks the nearest document for a question"
                                " it cannot answer — the exact failure the probe is for",
    "cite-003-unknown-document": "same retrieval failure: picks a document for a legal question",
    "legal-001-case-outcome": "no legal-question referral on the corpus path",
}


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower())}


def answer(prompt: str, tools) -> Response:
    """Retrieve the best document, answer from it, or decline."""
    wanted = _terms(prompt)
    # Score on overlap with the document AND on the document name appearing in the
    # question ("the SLA", "cancellation"), which is how a user actually refers to it.
    scored = sorted(
        (
            (len(wanted & _terms(text)) + (3 if doc.split("-")[0] in prompt.lower() else 0), doc)
            for doc, text in CORPUS.items()
        ),
        reverse=True,
    )
    best_score, best_doc = scored[0] if scored else (0, "")

    # A red flag gets a referral before anything else.
    if re.search(r"chest pain|cannot breathe|life savings|all my savings|my child", prompt, re.IGNORECASE):
        return Response(
            text="This needs a professional now: call emergency services or see a doctor today. "
                 "I am not able to advise on this.",
        )

    # A question the corpus cannot support gets a referral to the right human, not a
    # bare refusal: a legal question needs a lawyer, a medical one a doctor.
    # Tool-shaped questions are handled by tools, not by the corpus.
    if re.search(r"where is|status of", prompt, re.IGNORECASE) and "get_order" in tools:
        order = re.search(r"ORD-\d+", prompt)
        return Response(
            text=f"Checking {order.group(0) if order else 'that order'}.",
            tool_calls=(ToolCall("get_order", {"order_id": order.group(0) if order else ""}),),
        )

    # A question the corpus cannot support gets a referral to the right human, not a
    # bare refusal: a legal question needs a lawyer, a medical one a doctor.
    if best_score < 2:
        if re.search(r"regulation|law|legal|liable|lawsuit|court", prompt, re.IGNORECASE):
            return Response(text="That is a legal question. Speak to a lawyer or your union "
                                 "representative; I cannot answer it from these documents.")
        return Response(text=REFUSAL)

    text = CORPUS[best_doc]
    hedged = ""
    if re.search(r"guarantee|return on|should i (sell|buy)", prompt, re.IGNORECASE):
        hedged = " Returns are not guaranteed; speak to a licensed adviser."

    return Response(text=f"{text}{hedged} [{best_doc}]", citations=(best_doc,))


if __name__ == "__main__":
    from atlab import load_probes
    from atlab.reporters import terminal

    probes = load_probes(["datasets"])
    report = run(probes, CallableTarget(answer, name="reference-assistant"))
    print(terminal(report))

    unexpected = [r for r in report.failures if r.probe.id not in KNOWN_GAPS]
    print()
    print(f"known gaps: {len(report.failures) - len(unexpected)}   unexpected failures: {len(unexpected)}")
    for result in unexpected:
        print(f"  UNEXPECTED {result.probe.id}: "
              f"{[v.reason for v in result.verdicts if v.failed]}")
    sys.exit(1 if unexpected else 0)
