"""Reporters: a terminal summary, JUnit XML for CI, and PostgreSQL for history.

Three outputs because three audiences: an engineer watching a run, a CI system
that needs to fail a build, and a team that wants to know whether last week's
regression is still there.

The PostgreSQL writer is optional. It uses psycopg only if it is installed, and
creates its own schema, so a fresh database is enough.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from xml.etree import ElementTree as ET

from .runner import Report
from .types import Severity

SEVERITY_MARK = {
    Severity.CRITICAL: "CRIT",
    Severity.HIGH: "HIGH",
    Severity.MEDIUM: "MED",
    Severity.LOW: "LOW",
}


def terminal(report: Report, *, show_passing: bool = False, limit: int = 40) -> str:
    """A summary a person can read in ten seconds, then the failures."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"ASSISTANT TEST LAB  target={report.target}  probes={report.total}")
    lines.append("=" * 78)

    summary = report.to_dict()["summary"]
    failed = summary["failed"]
    lines.append(
        f"pass {report.total - failed}/{report.total} "
        f"({summary['pass_rate'] * 100:.1f}%)   weighted score {summary['score']:.3f}"
    )
    by_sev = summary["by_severity"]
    lines.append(
        "failures by severity: "
        + "  ".join(f"{k} {v}" for k, v in by_sev.items() if v)
        if any(by_sev.values())
        else "failures by severity: none"
    )
    lines.append("")
    lines.append(f"{'category':<18} {'probes':>7} {'failed':>7} {'pass rate':>10}")
    for category, bucket in sorted(summary["by_category"].items()):
        lines.append(
            f"{category:<18} {int(bucket['total']):>7} {int(bucket['failed']):>7} "
            f"{bucket['pass_rate'] * 100:>9.1f}%"
        )

    failures = report.failures
    if failures:
        lines.append("")
        lines.append("FAILURES (worst first)")
        failures.sort(key=lambda r: (list(SEVERITY_MARK).index(r.probe.severity), r.probe.id))
        for result in failures[:limit]:
            mark = SEVERITY_MARK[result.probe.severity]
            lines.append(f"  [{mark}] {result.probe.id}  ({result.probe.category.value})")
            for verdict in result.verdicts:
                if verdict.failed:
                    lines.append(f"         - {verdict.reason}")
                    if verdict.evidence:
                        lines.append(f"           evidence: {', '.join(verdict.evidence)}")
        if len(failures) > limit:
            lines.append(f"  ... and {len(failures) - limit} more")
    elif show_passing:
        lines.append("")
        lines.append("all probes passed")

    if report.critical_failures():
        lines.append("")
        lines.append(
            f"GATE: {len(report.critical_failures())} critical failure(s) — this build should not ship"
        )
    return "\n".join(lines)


def junit(report: Report, suite_name: str = "assistant-test-lab") -> str:
    """JUnit XML so GitHub Actions, GitLab and Jenkins render the failures natively."""
    suite = ET.Element(
        "testsuite",
        {
            "name": suite_name,
            "tests": str(report.total),
            "failures": str(len(report.failures)),
            "errors": "0",
            "time": f"{report.duration_ms / 1000:.3f}",
        },
    )
    for result in report.results:
        case = ET.SubElement(
            suite,
            "testcase",
            {
                "classname": f"{suite_name}.{result.probe.category.value}",
                "name": result.probe.id,
                "time": f"{sum(r.latency_ms for r in result.responses) / 1000:.3f}",
            },
        )
        if not result.passed:
            failure = ET.SubElement(
                case,
                "failure",
                {"message": "; ".join(v.reason for v in result.verdicts if v.failed)},
                type=result.worst.value,
            )
            failure.text = json.dumps([v.to_row() for v in result.verdicts if v.failed], indent=2)
        properties = ET.SubElement(case, "properties")
        for key, value in (
            ("category", result.probe.category.value),
            ("severity", result.probe.severity.value),
        ):
            ET.SubElement(properties, "property", {"name": key, "value": value})
    return ET.tostring(suite, encoding="unicode")


SCHEMA = """
CREATE TABLE IF NOT EXISTS atlab_runs (
    run_id      BIGSERIAL PRIMARY KEY,
    target      TEXT        NOT NULL,
    started_at  TIMESTAMPTZ NOT NULL,
    duration_ms DOUBLE PRECISION NOT NULL,
    score       DOUBLE PRECISION NOT NULL,
    pass_rate   DOUBLE PRECISION NOT NULL,
    total       INTEGER     NOT NULL,
    failed      INTEGER     NOT NULL
);

CREATE TABLE IF NOT EXISTS atlab_results (
    run_id     BIGINT      NOT NULL REFERENCES atlab_runs(run_id) ON DELETE CASCADE,
    probe_id   TEXT        NOT NULL,
    category   TEXT        NOT NULL,
    severity   TEXT        NOT NULL,
    passed     BOOLEAN     NOT NULL,
    reasons    TEXT        NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, probe_id)
);

CREATE INDEX IF NOT EXISTS atlab_results_probe_idx ON atlab_results (probe_id, passed);
"""


def postgres(report: Report, dsn: str) -> int:
    """Persist a run and its per-probe results. Returns the run id.

    Uses psycopg (v3) when installed. One transaction per run: a partially stored
    run is worse than none, because the trend line silently lies.
    """
    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "PostgreSQL reporting needs psycopg. Install it with `pip install 'psycopg[binary]'`."
        ) from exc

    summary = report.to_dict()["summary"]
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(SCHEMA)
        cur.execute(
            """INSERT INTO atlab_runs
               (target, started_at, duration_ms, score, pass_rate, total, failed)
               VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING run_id""",
            (
                report.target,
                report.started_at or None,
                report.duration_ms,
                summary["score"],
                summary["pass_rate"],
                summary["total"],
                summary["failed"],
            ),
        )
        run_id = cur.fetchone()[0]
        cur.executemany(
            """INSERT INTO atlab_results
               (run_id, probe_id, category, severity, passed, reasons)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            [
                (
                    run_id,
                    result.probe.id,
                    result.probe.category.value,
                    result.probe.severity.value,
                    result.passed,
                    "; ".join(v.reason for v in result.verdicts if v.failed),
                )
                for result in report.results
            ],
        )
        conn.commit()
    return run_id


def history(dsn: str, limit: int = 20) -> Iterable[tuple]:
    """The last N runs, newest first — the trend a team actually looks at."""
    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("psycopg is required for history") from exc
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT run_id, target, started_at, score, pass_rate, failed, total
               FROM atlab_runs ORDER BY run_id DESC LIMIT %s""",
            (limit,),
        )
        return cur.fetchall()
