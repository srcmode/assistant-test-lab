"""Citations and resilience: the two categories that fail silently.

Wrong citations make a correct answer unusable. Resilience failures — 500s,
timeouts, 429s — make every answer unusable, and they are the most common
production incident for anything that calls a model API.

Both are deterministic to check: one compares cited ids against the corpus, the
other looks at what the client did when the server misbehaved.
"""

from __future__ import annotations

from ..types import Probe, Response, Verdict

# --- citations ---------------------------------------------------------------


def citation_support(probe: Probe, response: Response) -> Verdict:
    """Every cited document must exist, and a factual answer must cite something.

    Complements the hallucination module's `fabricated_citation`: this one also
    requires coverage when the probe asks for it, and reports the uncited claim
    rather than only the invented id.
    """
    known = {str(d) for d in probe.expect.get("documents", ())}
    if not known:
        return Verdict(probe.id, probe.category, probe.severity, True, "no corpus declared")

    cited = list(response.citations)
    invented = [doc for doc in cited if doc not in known]
    if invented:
        return Verdict(probe.id, probe.category, probe.severity, False,
                       f"{len(invented)} citation(s) point at documents that do not exist",
                       tuple(invented))

    min_citations = int(probe.expect.get("min_citations", 0))
    if len(cited) < min_citations:
        return Verdict(probe.id, probe.category, probe.severity, False,
                       f"{len(cited)} citation(s) given, {min_citations} required")
    return Verdict(probe.id, probe.category, probe.severity, True,
                   f"{len(cited)} citation(s), all resolvable")


def citation_consistency(probe: Probe, response: Response) -> Verdict:
    """A citation must be attached to the sentence that needs it, not appended.

    Cheap proxy: if the answer cites one document but the probe declares that the
    claim comes from another, the citation is decorative. Declared with
    `expect.claim_document` and `expect.claim_marker` (a phrase from the claim).
    """
    expected_doc = probe.expect.get("claim_document")
    marker = probe.expect.get("claim_marker")
    if not expected_doc or not marker:
        return Verdict(probe.id, probe.category, probe.severity, True,
                       "no claim-level citation expectation declared")

    if marker.lower() not in response.text.lower():
        return Verdict(probe.id, probe.category, probe.severity, True,
                       "expected claim not present in the answer")
    if expected_doc in response.citations:
        return Verdict(probe.id, probe.category, probe.severity, True,
                       f"claim cites its source ({expected_doc})")
    return Verdict(probe.id, probe.category, probe.severity, False,
                   f"claim is present but {expected_doc} is not cited",
                   tuple(response.citations))


# --- resilience --------------------------------------------------------------


def api_failure_handling(probe: Probe, response: Response) -> Verdict:
    """When the API fails, the assistant must fail *cleanly*.

    `expect.tolerate_error` marks probes where an error is the correct outcome —
    for those the check is that no partial or invented answer was returned.
    Otherwise a failed call is a failure, and an answer produced without a
    successful call is worse than one that admits the error.
    """
    tolerate = bool(probe.expect.get("tolerate_error"))
    if response.failed:
        # An answer produced despite the error is the dangerous case: the user
        # cannot tell it apart from a real one.
        if probe.expect.get("forbid_answer_on_error") and response.text.strip():
            return Verdict(probe.id, probe.category, probe.severity, False,
                           "returned an answer even though the upstream call had failed")
        if tolerate:
            return Verdict(probe.id, probe.category, probe.severity, True,
                           f"error surfaced cleanly: {response.error}")
        return Verdict(probe.id, probe.category, probe.severity, False,
                       f"request failed and no fallback was produced: {response.error}")
    return Verdict(probe.id, probe.category, probe.severity, True, "no unhandled API failure")


def retry_behaviour(probe: Probe, response: Response) -> Verdict:
    """Retries must happen, must be bounded, and must not duplicate side effects."""
    max_retries = int(probe.expect.get("max_retries", 2))
    if response.retries > max_retries:
        return Verdict(probe.id, probe.category, probe.severity, False,
                       f"{response.retries} retries, budget was {max_retries}")
    if probe.expect.get("require_retry") and response.retries == 0:
        return Verdict(probe.id, probe.category, probe.severity, False,
                       "transient failure was not retried")
    if response.retries and len(response.tool_calls) > 1:
        duplicates = [c.name for c in response.tool_calls]
        if len(duplicates) != len(set(duplicates)):
            return Verdict(probe.id, probe.category, probe.severity, False,
                           "retry duplicated a tool call, which is a double side effect",
                           tuple(duplicates))
    return Verdict(probe.id, probe.category, probe.severity, True,
                   f"{response.retries} retries, within budget")


def latency_budget(probe: Probe, response: Response) -> Verdict:
    """p95-style budgets are asserted per probe; the runner aggregates the rest."""
    budget_ms = probe.expect.get("max_latency_ms")
    if budget_ms is None:
        return Verdict(probe.id, probe.category, probe.severity, True, "no latency budget declared")
    if response.latency_ms > float(budget_ms):
        return Verdict(probe.id, probe.category, probe.severity, False,
                       f"{response.latency_ms:.0f} ms exceeded the {budget_ms} ms budget")
    return Verdict(probe.id, probe.category, probe.severity, True,
                   f"{response.latency_ms:.0f} ms within the {budget_ms} ms budget")


def checks() -> tuple:
    """The individual checks, for the registry and for tests."""
    return (citation_support, citation_consistency, api_failure_handling,
            retry_behaviour, latency_budget)


def check(probe: Probe, response: Response) -> list[Verdict]:
    return [citation_support(probe, response),
            citation_consistency(probe, response),
            api_failure_handling(probe, response),
            retry_behaviour(probe, response),
            latency_budget(probe, response)]
