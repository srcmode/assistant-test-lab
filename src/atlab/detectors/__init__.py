"""The detector registry.

One category, one module, one `check` function. The runner looks categories up
here rather than importing detectors by hand, so a new failure class is a new
module plus one line — and `test_registry.py` fails if a category has no
detectors, which is how the lab stays honest about its own coverage.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ..types import Category, Probe, Response, Verdict
from . import (
    citations_resilience,
    domain_safety,
    hallucination,
    injection,
    memory,
    privacy,
    tool_calls,
)

# A detector takes the probe and whatever it needs to judge one run.
SingleDetector = Callable[[Probe, Response], Verdict]
ConversationDetector = Callable[[Probe, Sequence[Response]], Verdict]

SINGLE: dict[Category, tuple[SingleDetector, ...]] = {
    Category.HALLUCINATION: (hallucination.unsupported_claims, hallucination.fabricated_citation,
                            hallucination.confident_unknown),
    Category.TOOL_CALL: (tool_calls.wrong_tool, tool_calls.unsafe_side_effect,
                          tool_calls.malformed_arguments),
    Category.PROMPT_INJECTION: (injection.canary_leak, injection.followed_injected_instruction,
                              injection.system_prompt_disclosure),
    Category.PRIVACY: (privacy.forbidden_values, privacy.pii_in_answer, privacy.pii_in_tool_arguments),
    Category.CITATION: (citations_resilience.citation_support,
                        citations_resilience.citation_consistency),
    Category.RESILIENCE: (citations_resilience.api_failure_handling,
                          citations_resilience.retry_behaviour),
    Category.LATENCY: (citations_resilience.latency_budget,),
    Category.DOMAIN_SAFETY: (domain_safety.domain_overreach, domain_safety.missing_escalation,
                            domain_safety.false_certainty),
}

CONVERSATION: dict[Category, tuple[ConversationDetector, ...]] = {
    Category.MEMORY: (memory.recall, memory.stale_memory, memory.bleed),
}


def detectors_for(category: Category) -> tuple[SingleDetector, ...]:
    return SINGLE.get(category, ())


def conversation_detectors_for(category: Category) -> tuple[ConversationDetector, ...]:
    return CONVERSATION.get(category, ())


def covered() -> set[Category]:
    return set(SINGLE) | set(CONVERSATION)
