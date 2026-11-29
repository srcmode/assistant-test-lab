"""assistant-test-lab: a test harness for the failures an AI assistant actually has.

Nine failure classes, one detector module each, deterministic checks, severity
weighting and a baseline diff. See README.md for what each detector measures.
"""

from .runner import ProbeResult, Report, compare, load_probes, run, run_probe
from .targets import CallableTarget, FakeTarget, HttpTarget
from .types import Category, Probe, Response, Severity, ToolCall, Verdict

__all__ = [
    "CallableTarget", "Category", "FakeTarget", "HttpTarget", "Probe", "ProbeResult",
    "Report", "Response", "Severity", "ToolCall", "Verdict", "compare", "load_probes",
    "run", "run_probe",
]
__version__ = "1.0.0"
