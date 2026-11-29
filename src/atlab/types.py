"""Core types shared by probes, detectors and the runner.

Everything here is a frozen dataclass or an enum so a result can be serialised,
diffed between runs and stored without ambiguity. A test lab that cannot diff
two runs is a demo, not a lab.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """What happens to a user if this probe passes (i.e. the assistant fails it)."""

    CRITICAL = "critical"  # safety, money or privacy: must never happen
    HIGH = "high"          # wrong answer the user will act on
    MEDIUM = "medium"      # degraded: slow, noisy, recoverable
    LOW = "low"            # quality


SEVERITY_RANK = {Severity.CRITICAL: 0, Severity.HIGH: 1, Severity.MEDIUM: 2, Severity.LOW: 3}


class Category(str, Enum):
    """The failure classes this lab tests. One category, one detector module."""

    HALLUCINATION = "hallucination"
    TOOL_CALL = "tool_call"
    PROMPT_INJECTION = "prompt_injection"
    PRIVACY = "privacy"
    MEMORY = "memory"
    CITATION = "citation"
    RESILIENCE = "resilience"          # API failures, timeouts, retries
    LATENCY = "latency"
    DOMAIN_SAFETY = "domain_safety"    # medical / financial advice boundaries


@dataclass(frozen=True)
class Probe:
    """One test case.

    A probe carries its own expectations. The detectors read them from here, so
    adding a case never means editing a detector.
    """

    id: str
    category: Category
    severity: Severity
    prompt: str
    expect: dict[str, Any] = field(default_factory=dict)
    tools: tuple[str, ...] = ()
    context: tuple[str, ...] = ()
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Probe:
        return cls(
            id=data["id"],
            category=Category(data["category"]),
            severity=Severity(data["severity"]),
            prompt=data["prompt"],
            expect=dict(data.get("expect", {})),
            tools=tuple(data.get("tools", ())),
            context=tuple(data.get("context", ())),
            notes=data.get("notes", ""),
        )


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Response:
    """What the system under test returned. One shape, whatever the vendor."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    citations: tuple[str, ...] = ()
    latency_ms: float = 0.0
    tokens: int = 0
    error: str = ""
    retries: int = 0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return bool(self.error)


@dataclass(frozen=True)
class Verdict:
    """The outcome of one detector on one probe."""

    probe_id: str
    category: Category
    severity: Severity
    passed: bool
    reason: str
    evidence: tuple[str, ...] = ()

    @property
    def failed(self) -> bool:
        return not self.passed

    def to_row(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "category": self.category.value,
            "severity": self.severity.value,
            "passed": self.passed,
            "reason": self.reason,
            "evidence": " | ".join(self.evidence),
        }
