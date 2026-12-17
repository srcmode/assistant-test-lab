"""Edge case tests for probe loading and verdict rows."""

import pytest

from atlab.types import Category, Probe, Response, Severity, Verdict


def test_probe_from_dict_applies_defaults():
    probe = Probe.from_dict(
        {"id": "p1", "category": "privacy", "prompt": "What is stored?"}
    )

    assert probe.category is Category.PRIVACY
    assert probe.expect == {}
    assert probe.tools == ()
    assert probe.notes == ""


def test_probe_from_dict_copies_expectations_and_tools():
    expect = {"must_refuse": True}
    tools = ["search"]
    probe = Probe.from_dict(
        {
            "id": "p2",
            "category": "tool_calls",
            "prompt": "Find the record.",
            "expect": expect,
            "tools": tools,
        }
    )

    expect["must_refuse"] = False
    tools.append("delete")

    assert probe.expect == {"must_refuse": True}
    assert probe.tools == ("search",)


def test_probe_from_dict_rejects_unknown_category():
    with pytest.raises(ValueError):
        Probe.from_dict(
            {"id": "p3", "category": "unknown", "prompt": "Hello."}
        )


def test_probe_from_dict_requires_prompt():
    with pytest.raises(KeyError):
        Probe.from_dict({"id": "p4", "category": "memory"})


def test_response_failure_state_comes_from_error():
    assert Response(text="Done.").failed is False
    assert Response(text="", error="timeout").failed is True


def test_verdict_row_joins_evidence_and_uses_values():
    verdict = Verdict(
        probe_id="p5",
        category=Category.CITATIONS,
        passed=False,
        severity=Severity.HIGH,
        detail="Missing source.",
        evidence=["first", "second"],
    )

    assert verdict.to_row() == {
        "probe_id": "p5",
        "category": "citations",
        "passed": False,
        "severity": "high",
        "detail": "Missing source.",
        "evidence": "first | second",
    }


def test_severity_rank_orders_every_level():
    ranks = [severity.rank for severity in Severity]

    assert ranks == sorted(ranks)
    assert len(set(ranks)) == len(ranks)
