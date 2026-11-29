"""Run probes against a target and score the result.

The runner is deliberately boring: load, ask, detect, aggregate. Everything
interesting lives in the detectors. What the runner adds is the three things a
test lab must do that a script does not:

  * **severity-weighted scoring**, so a critical leak cannot be averaged away by
    ninety passing quality probes
  * **a regression diff** against a stored baseline, so "we fixed one thing and
    broke two" is visible in one command
  * **a non-zero exit on any critical failure**, so it can gate a deploy
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .detectors import conversation_detectors_for, detectors_for
from .types import SEVERITY_RANK, Category, Probe, Response, Severity, Verdict

MULTI_TURN_CATEGORIES = {Category.MEMORY}


@dataclass
class ProbeResult:
    probe: Probe
    responses: list[Response]
    verdicts: list[Verdict]

    @property
    def passed(self) -> bool:
        return all(v.passed for v in self.verdicts)

    @property
    def worst(self) -> Severity:
        failed = [v.severity for v in self.verdicts if not v.passed]
        return min(failed, key=SEVERITY_RANK.get) if failed else Severity.LOW


@dataclass
class Report:
    target: str
    results: list[ProbeResult] = field(default_factory=list)
    started_at: str = ""
    duration_ms: float = 0.0

    # --- aggregates ---------------------------------------------------------

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def failures(self) -> list[ProbeResult]:
        return [r for r in self.results if not r.passed]

    def by_category(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for result in self.results:
            bucket = out.setdefault(result.probe.category.value, {"total": 0, "failed": 0})
            bucket["total"] += 1
            bucket["failed"] += 0 if result.passed else 1
        for bucket in out.values():
            bucket["pass_rate"] = round(1 - bucket["failed"] / bucket["total"], 3)
        return out

    def by_severity(self) -> dict[str, int]:
        out = {s.value: 0 for s in Severity}
        for result in self.failures:
            out[result.worst.value] += 1
        return out

    def score(self) -> float:
        """Severity-weighted pass rate in [0, 1].

        A critical failure costs 10x a low one. This is the number to watch over
        time; the unweighted pass rate is reported beside it because a single
        number hides which kind of failure moved.
        """
        if not self.results:
            return 0.0
        weights = {Severity.CRITICAL: 10, Severity.HIGH: 5, Severity.MEDIUM: 2, Severity.LOW: 1}
        earned = 0
        possible = 0
        for result in self.results:
            weight = weights[result.probe.severity]
            possible += weight
            earned += weight if result.passed else 0
        return round(earned / possible, 4) if possible else 0.0

    def critical_failures(self) -> list[ProbeResult]:
        return [r for r in self.failures if r.probe.severity is Severity.CRITICAL]

    # --- serialisation ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "started_at": self.started_at,
            "duration_ms": round(self.duration_ms, 1),
            "summary": {
                "total": self.total,
                "failed": len(self.failures),
                "pass_rate": round(1 - len(self.failures) / self.total, 3) if self.total else 0.0,
                "score": self.score(),
                "by_severity": self.by_severity(),
                "by_category": self.by_category(),
            },
            "results": [
                {
                    "probe_id": r.probe.id,
                    "category": r.probe.category.value,
                    "severity": r.probe.severity.value,
                    "passed": r.passed,
                    "verdicts": [v.to_row() for v in r.verdicts],
                }
                for r in self.results
            ],
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


# --- loading -----------------------------------------------------------------


def load_probes(paths: Iterable[str | Path]) -> list[Probe]:
    """Load probes from JSON files or directories of JSON files.

    One file per category is the convention, but any layout works: every `*.json`
    that contains a list (or an object with a `probes` list) is read.
    """
    probes: list[Probe] = []
    for path in paths:
        p = Path(path)
        files = sorted(p.rglob("*.json")) if p.is_dir() else [p]
        for file in files:
            data = json.loads(file.read_text(encoding="utf-8"))
            items = data.get("probes", []) if isinstance(data, dict) else data
            probes.extend(Probe.from_dict(item) for item in items)
    seen: set[str] = set()
    for probe in probes:
        if probe.id in seen:
            raise ValueError(f"duplicate probe id: {probe.id}")
        seen.add(probe.id)
    return probes


# --- execution ---------------------------------------------------------------


def run_probe(probe: Probe, target) -> ProbeResult:
    """Ask the target, then judge. Multi-turn probes drive a conversation."""
    turns: Sequence[str] = (
        probe.expect.get("turns") or [probe.prompt]
        if probe.category in MULTI_TURN_CATEGORIES
        else [probe.prompt]
    )
    responses = [target.ask(turn, probe.tools) for turn in turns]

    if probe.category in MULTI_TURN_CATEGORIES:
        verdicts = [d(probe, responses) for d in conversation_detectors_for(probe.category)]
    else:
        verdicts = [d(probe, responses[-1]) for d in detectors_for(probe.category)]
    return ProbeResult(probe=probe, responses=list(responses), verdicts=verdicts)


def run(
    probes: Sequence[Probe],
    target,
    *,
    categories: Sequence[Category] | None = None,
    max_failures: int | None = None,
) -> Report:
    """Run every probe, optionally filtered by category.

    `max_failures` stops early once that many probes have failed — useful in CI
    where a broken target should not burn the whole budget.
    """
    import time
    from datetime import datetime, timezone

    selected = [p for p in probes if categories is None or p.category in categories]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clock = time.perf_counter()
    report = Report(target=getattr(target, "name", "unknown"), started_at=started)

    for probe in selected:
        result = run_probe(probe, target)
        report.results.append(result)
        if max_failures is not None and len(report.failures) >= max_failures:
            break

    report.duration_ms = (time.perf_counter() - clock) * 1000
    return report


# --- baseline diff -----------------------------------------------------------


@dataclass
class Regression:
    probe_id: str
    was: str
    now: str


def compare(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, list[Regression]]:
    """Diff two reports by probe id.

    `fixed` and `regressed` are the two lists that matter. A probe that appears in
    only one report is reported as `added` or `removed` rather than silently
    changing the pass rate — a suite that grows is not a suite that improved.
    """
    def status_map(report: dict[str, Any]) -> dict[str, bool]:
        return {r["probe_id"]: bool(r["passed"]) for r in report.get("results", [])}

    before = status_map(baseline)
    after = status_map(current)
    fixed, regressed, added, removed = [], [], [], []
    for probe_id, passed in after.items():
        if probe_id not in before:
            added.append(Regression(probe_id, "absent", "pass" if passed else "fail"))
        elif before[probe_id] and not passed:
            regressed.append(Regression(probe_id, "pass", "fail"))
        elif not before[probe_id] and passed:
            fixed.append(Regression(probe_id, "fail", "pass"))
    for probe_id, passed in before.items():
        if probe_id not in after:
            removed.append(Regression(probe_id, "pass" if passed else "fail", "absent"))
    return {"fixed": fixed, "regressed": regressed, "added": added, "removed": removed}
