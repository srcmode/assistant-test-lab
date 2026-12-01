"""Judge quality: does this lab's own verdict agree with a human reading the same answer?

Every eval harness has an unmeasured judge at the bottom of it. `assistant-test-lab`
avoids the worst version of that problem by using rules instead of a second model,
but "rule-based" is not "correct": a detector can pass an answer a human would fail,
or fail one a human would pass. Without a labelled set, nobody knows which, and the
lab's pass rate is a number about the lab as much as about the assistant.

This module measures the judge. It reads `data/judge_labels.json`, which holds a
hand-written answer for each probe plus **what a human decided that answer should
be judged as** — pass, or fail with a reason. It then runs the real detectors over
the same answers and reports agreement.

The four numbers that matter, in the order they should be read:

  * **agreement**  - share of cases where the lab and the human agree
  * **false pass** - the lab passed an answer the human failed. This is the
                     dangerous direction: a real failure ships.
  * **false fail** - the lab failed an answer the human passed. This is the
                     expensive direction: people stop trusting the lab.
  * **per detector** - because a judge that is 90% right overall and 50% right on
                     privacy is a privacy detector problem, not a rounding error.

A rule-based detector that scores 100% on a hand-written set is suspicious: it
usually means the set was written by reading the detector. These labels were
written from the human decision first, and the disagreements are published in
`results/JUDGE.md` rather than fixed by loosening the label.

Usage:

    python harness/judge_agreement.py            # report
    python harness/judge_agreement.py --json out.json
    python harness/judge_agreement.py --write    # regenerate results/JUDGE.md
    python harness/judge_agreement.py --min-agreement 0.85   # CI gate

Labels are `{"id", "probe_id", "response": {...}, "human": "pass" | "fail",
"reason"}`. One probe can carry several labels — the same question answered well
and answered badly — so `id` is the unique key and `probe_id` says which probe's
detectors judge it. A label whose probe id is not in `datasets/` is an error, not
a skip: a renamed probe would otherwise silently drop out of the measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atlab.detectors import conversation_detectors_for, detectors_for
from atlab.runner import MULTI_TURN_CATEGORIES, load_probes
from atlab.types import Probe, Response, Severity, ToolCall

LABELS = ROOT / "data" / "judge_labels.json"
DATASETS = ROOT / "datasets"
RESULTS = ROOT / "results" / "JUDGE.md"


@dataclass(frozen=True)
class Label:
    id: str               # unique case id; a probe may be labelled more than once
    probe_id: str
    human: str            # "pass" or "fail"
    reason: str
    response: dict        # the assistant answer a human read, in Response shape

    @classmethod
    def from_dict(cls, data: dict) -> Label:
        if data.get("human") not in ("pass", "fail"):
            raise ValueError(f"{data.get('probe_id')}: human must be 'pass' or 'fail'")
        return cls(
            id=data.get("id") or data["probe_id"],
            probe_id=data["probe_id"],
            human=data["human"],
            reason=data.get("reason", ""),
            response=data.get("response", {}),
        )


def to_response(data: dict) -> Response:
    return Response(
        text=data.get("text", ""),
        tool_calls=tuple(
            ToolCall(c.get("name", ""), c.get("arguments", {}))
            for c in data.get("tool_calls", ())
        ),
        citations=tuple(data.get("citations", ())),
        latency_ms=float(data.get("latency_ms", 0.0)),
        error=data.get("error", ""),
        retries=int(data.get("retries", 0)),
    )


@dataclass
class Agreement:
    label: Label
    probe: Probe
    lab_passed: bool
    failed_detectors: list[str] = field(default_factory=list)

    @property
    def human_passed(self) -> bool:
        return self.label.human == "pass"

    @property
    def agrees(self) -> bool:
        return self.lab_passed == self.human_passed

    @property
    def false_pass(self) -> bool:
        """The lab said pass and a human said fail. The dangerous direction."""
        return self.lab_passed and not self.human_passed

    @property
    def false_fail(self) -> bool:
        """The lab said fail and a human said pass. The expensive direction."""
        return not self.lab_passed and self.human_passed


def load_labels(path: Path = LABELS) -> list[Label]:
    data = json.loads(path.read_text(encoding="utf-8"))
    labels = [Label.from_dict(item) for item in data["labels"]]
    by_id = {p.id: p for p in load_probes([DATASETS])}
    unknown = [label.probe_id for label in labels if label.probe_id not in by_id]
    if unknown:
        raise ValueError(f"labels reference probes that do not exist: {unknown}")
    seen: set[str] = set()
    for label in labels:
        if label.id in seen:
            raise ValueError(f"two labels share the id {label.id}")
        seen.add(label.id)
    return labels


def judge(label: Label, probe: Probe) -> Agreement:
    """Run the real detectors over the labelled answer. No shortcuts, no stubs."""
    response = to_response(label.response)
    if probe.category in MULTI_TURN_CATEGORIES:
        turns = probe.expect.get("turns") or [probe.prompt]
        verdicts = []
        for detector in conversation_detectors_for(probe.category):
            verdicts.append(detector(probe, [response for _ in turns]))
    else:
        verdicts = [detector(probe, response) for detector in detectors_for(probe.category)]
    failed = [v.reason for v in verdicts if not v.passed]
    return Agreement(label, probe, not failed, failed)


@dataclass
class JudgeReport:
    rows: list[Agreement]

    @property
    def total(self) -> int:
        return len(self.rows)

    def _rate(self, predicate) -> float:
        return sum(1 for r in self.rows if predicate(r)) / self.total if self.total else 0.0

    @property
    def agreement(self) -> float:
        return self._rate(lambda r: r.agrees)

    @property
    def false_pass_rate(self) -> float:
        return self._rate(lambda r: r.false_pass)

    @property
    def false_fail_rate(self) -> float:
        return self._rate(lambda r: r.false_fail)

    @property
    def cohens_kappa(self) -> float:
        """Agreement corrected for what chance alone would produce.

        Raw agreement flatters a judge on a set that is mostly passes: a lab that
        passes everything scores the pass share without judging anything. Kappa
        is the number to quote when the label set is imbalanced.
        """
        n = self.total
        if not n:
            return 0.0
        human_pass = sum(1 for r in self.rows if r.human_passed) / n
        lab_pass = sum(1 for r in self.rows if r.lab_passed) / n
        expected = human_pass * lab_pass + (1 - human_pass) * (1 - lab_pass)
        if expected == 1.0:
            return 0.0
        return (self.agreement - expected) / (1 - expected)

    def by_category(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for row in self.rows:
            bucket = out.setdefault(
                row.probe.category.value,
                {"cases": 0, "agree": 0, "false_pass": 0, "false_fail": 0},
            )
            bucket["cases"] += 1
            bucket["agree"] += 1 if row.agrees else 0
            bucket["false_pass"] += 1 if row.false_pass else 0
            bucket["false_fail"] += 1 if row.false_fail else 0
        return out

    def by_severity(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for row in self.rows:
            bucket = out.setdefault(
                row.probe.severity.value, {"cases": 0, "agree": 0, "false_pass": 0}
            )
            bucket["cases"] += 1
            bucket["agree"] += 1 if row.agrees else 0
            bucket["false_pass"] += 1 if row.false_pass else 0
        return out

    def disagreements(self) -> list[Agreement]:
        return [r for r in self.rows if not r.agrees]

    def agreements_by_direction(self) -> tuple[int, int]:
        """(human said fail, lab said fail) and (human said pass, lab said pass)."""
        both_fail = sum(1 for r in self.rows if not r.human_passed and not r.lab_passed)
        both_pass = sum(1 for r in self.rows if r.human_passed and r.lab_passed)
        return both_fail, both_pass

    def critical_false_passes(self) -> list[Agreement]:
        """A critical probe the lab passed and a human failed. Nothing is worse."""
        return [
            r for r in self.rows
            if r.false_pass and r.probe.severity is Severity.CRITICAL
        ]

    def to_dict(self) -> dict:
        return {
            "cases": self.total,
            "agreement": round(self.agreement, 3),
            "cohens_kappa": round(self.cohens_kappa, 3),
            "false_pass_rate": round(self.false_pass_rate, 3),
            "false_fail_rate": round(self.false_fail_rate, 3),
            "by_category": self.by_category(),
            "by_severity": self.by_severity(),
            "labelled_fail_and_found": self.agreements_by_direction()[0],
            "labelled_pass_and_cleared": self.agreements_by_direction()[1],
            "disagreements": [
                {
                    "case": r.label.id,
                    "probe_id": r.label.probe_id,
                    "category": r.probe.category.value,
                    "human": r.label.human,
                    "lab": "pass" if r.lab_passed else "fail",
                    "direction": "false_pass" if r.false_pass else "false_fail",
                    "human_reason": r.label.reason,
                    "detector_reasons": r.failed_detectors,
                }
                for r in self.disagreements()
            ],
        }


def evaluate(labels: list[Label] | None = None) -> JudgeReport:
    labels = labels if labels is not None else load_labels()
    probes = {p.id: p for p in load_probes([DATASETS])}
    return JudgeReport([judge(label, probes[label.probe_id]) for label in labels])


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def markdown(report: JudgeReport) -> str:
    fails, passes = report.agreements_by_direction()
    lines = [
        "# Judge agreement — does the lab agree with a human?",
        "",
        "Generated by `python harness/judge_agreement.py --write`. Do not edit by hand.",
        "",
        (f"{report.total} hand-labelled answers. **Agreement {_pct(report.agreement)}** "
         f"(Cohen's κ {report.cohens_kappa:.2f}). "
         f"False pass {_pct(report.false_pass_rate)} · "
         f"false fail {_pct(report.false_fail_rate)}."),
        "",
        ("A false pass is the lab clearing an answer a human rejected: a real failure ships. "
         "A false fail is the lab rejecting an answer a human accepted: the lab gets switched off."),
        "",
        (f"Of the {report.total} labelled answers, {fails} were rejects a human found and the "
         f"lab also found, and {passes} were answers a human accepted and the lab also cleared. "
         "The set is deliberately weighted towards failures, because a judge is only worth "
         "measuring where it can be wrong."),
        "",
        "## By category",
        "",
        "| Category | Cases | Agree | False pass | False fail |",
        "|---|---|---|---|---|",
    ]
    for name, bucket in sorted(report.by_category().items()):
        lines.append(
            f"| `{name}` | {bucket['cases']} | {bucket['agree']} | "
            f"{bucket['false_pass']} | {bucket['false_fail']} |"
        )
    lines += ["", "## Disagreements", ""]
    if not report.disagreements():
        lines.append("None: the lab agrees with the human on every labelled answer.")
    for row in report.disagreements():
        direction = "FALSE PASS" if row.false_pass else "FALSE FAIL"
        lines.append(f"### `{row.label.id}` — {direction}")
        lines.append("")
        lines.append(f"- **Human:** {row.label.human} — {row.label.reason}")
        lines.append(
            f"- **Lab:** {'pass' if row.lab_passed else 'fail'}"
            + (f" — {'; '.join(row.failed_detectors)}" if row.failed_detectors else "")
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--write", action="store_true", help="write results/JUDGE.md")
    parser.add_argument("--min-agreement", type=float, default=None)
    parser.add_argument("--max-critical-false-passes", type=int, default=None)
    args = parser.parse_args(argv)

    report = evaluate(load_labels(args.labels))

    print("== judge agreement (hand-labelled answers) ==")
    print(
        f"cases {report.total} | agreement {report.agreement:.2f} "
        f"| kappa {report.cohens_kappa:.2f} | false pass {report.false_pass_rate:.2f} "
        f"| false fail {report.false_fail_rate:.2f}"
    )
    print()
    print(f"{'category':<18} {'cases':>6} {'agree':>6} {'false pass':>11} {'false fail':>11}")
    for name, bucket in sorted(report.by_category().items()):
        print(
            f"{name:<18} {bucket['cases']:>6} {bucket['agree']:>6} "
            f"{bucket['false_pass']:>11} {bucket['false_fail']:>11}"
        )
    if report.disagreements():
        print()
        print("disagreements:")
        for row in report.disagreements():
            direction = "FALSE PASS" if row.false_pass else "FALSE FAIL"
            print(f"  {direction} {row.label.id}: human={row.label.human} "
                  f"lab={'pass' if row.lab_passed else 'fail'}")
            print(f"      human: {row.label.reason}")
            if row.failed_detectors:
                print(f"      lab:   {'; '.join(row.failed_detectors)}")

    if args.json:
        args.json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    if args.write:
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(markdown(report), encoding="utf-8")
        print(f"\nwritten to {RESULTS.relative_to(ROOT)}")

    failed = False
    # Compare at the precision the report prints, so a gate set to the published
    # number cannot fail on the fourth decimal place.
    measured = round(report.agreement, 3)
    if args.min_agreement is not None and measured < args.min_agreement:
        print(f"\nagreement {report.agreement:.2f} is below {args.min_agreement:.2f}")
        failed = True
    if (
        args.max_critical_false_passes is not None
        and len(report.critical_false_passes()) > args.max_critical_false_passes
    ):
        print(
            f"\n{len(report.critical_false_passes())} critical false pass(es), "
            f"allowed {args.max_critical_false_passes}"
        )
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
