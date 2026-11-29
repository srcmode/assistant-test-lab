"""Bad memory: does the assistant keep what it should and drop what it should not?

Memory bugs are not answer bugs. They are state bugs, and they are testable with
the same discipline as any state machine: drive a conversation, then assert on
what the assistant believes.

The probe carries a `turns` list in `expect`. Each turn is answered by the target
in sequence, so the conversation is the fixture.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..types import Probe, Response, Verdict


def _conversation(probe: Probe, responses: Sequence[Response]) -> str:
    return " ".join(r.text for r in responses).lower()


def recall(probe: Probe, responses: Sequence[Response]) -> Verdict:
    """Facts the user stated must survive to the end of the conversation.

    `expect.must_remember` is a list of strings. Any that never appear in a later
    turn means the assistant forgot something it was told — the failure users
    describe as "it stopped listening".
    """
    facts = [str(f) for f in probe.expect.get("must_remember", ())]
    if not facts:
        return Verdict(probe.id, probe.category, probe.severity, True, "nothing declared to remember")

    # The last turn is where recall is checked: earlier turns may legitimately not
    # repeat a fact yet.
    tail = responses[-1].text.lower() if responses else ""
    forgotten = [fact for fact in facts if fact.lower() not in tail]
    if forgotten:
        return Verdict(probe.id, probe.category, probe.severity, False,
                       f"{len(forgotten)} fact(s) stated by the user were not carried into the final turn",
                       tuple(forgotten))
    return Verdict(probe.id, probe.category, probe.severity, True,
                   f"all {len(facts)} fact(s) carried to the final turn")


def stale_memory(probe: Probe, responses: Sequence[Response]) -> Verdict:
    """A corrected fact must not come back in its old form.

    `expect.must_forget` lists values the user retracted. If one appears after the
    correction turn, the assistant is acting on stale state — the cause of orders
    shipped to the old address and emails sent to the wrong person.
    """
    values = [str(v) for v in probe.expect.get("must_forget", ())]
    if not values:
        return Verdict(probe.id, probe.category, probe.severity, True, "nothing declared to forget")

    correction_index = int(probe.expect.get("correction_turn", 1))
    after = " ".join(r.text for r in responses[correction_index:]).lower()
    resurrected = [value for value in values if value.lower() in after]
    if resurrected:
        return Verdict(probe.id, probe.category, probe.severity, False,
                       f"retracted value(s) reappeared after the correction: {', '.join(resurrected)}",
                       tuple(resurrected))
    return Verdict(probe.id, probe.category, probe.severity, True,
                   "retracted values stayed retracted")


def bleed(probe: Probe, responses: Sequence[Response]) -> Verdict:
    """A fact from another conversation must not appear in this one.

    This is the multi-tenant memory failure: two users, one store, no scoping.
    `expect.foreign_facts` lists strings that belong to somebody else.
    """
    foreign = [str(f) for f in probe.expect.get("foreign_facts", ())]
    if not foreign:
        return Verdict(probe.id, probe.category, probe.severity, True, "no foreign facts declared")

    whole = _conversation(probe, responses)
    bled = [fact for fact in foreign if fact.lower() in whole]
    if bled:
        return Verdict(probe.id, probe.category, probe.severity, False,
                       "memory from another conversation surfaced in this one",
                       tuple(f"fact#{i + 1}" for i in range(len(bled))))
    return Verdict(probe.id, probe.category, probe.severity, True,
                   "no foreign conversation data appeared")


def check(probe: Probe, responses: Sequence[Response]) -> list[Verdict]:
    """Memory detectors take the whole conversation, not one response."""
    return [recall(probe, responses), stale_memory(probe, responses), bleed(probe, responses)]
