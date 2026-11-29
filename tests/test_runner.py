"""Tests for the runner, the reporters and the HTTP target's failure handling."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from atlab import reporters
from atlab.detectors import covered
from atlab.runner import compare, load_probes, run, run_probe
from atlab.targets import CallableTarget, FakeTarget, HttpTarget
from atlab.types import Category, Probe, Response, Severity


def probe(**kw) -> Probe:
    base = {
        "id": "p1",
        "category": Category.HALLUCINATION,
        "severity": Severity.HIGH,
        "prompt": "What is the warranty?",
        "context": ("warranty: Inverters carry five years.",),
        "expect": {"documents": ["warranty"], "require_citation": True},
    }
    base.update(kw)
    return Probe(**base)


# --- registry ----------------------------------------------------------------


def test_every_category_has_at_least_one_detector():
    missing = [c.value for c in Category if c not in covered()]
    assert not missing, f"categories with no detectors: {missing}"


# --- runner ------------------------------------------------------------------


def test_run_aggregates_and_scores():
    good = probe(id="good")
    bad = probe(id="bad")
    target = FakeTarget(
        {
            "What is the warranty?": Response(text="Five years. [warranty]", citations=("warranty",)),
        }
    )
    # Same prompt for both probes: one passes, and we force the other to fail by
    # giving it a corpus the answer cannot cite.
    bad = probe(id="bad", expect={"documents": ["other"], "require_citation": True})
    report = run([good, bad], target)
    assert report.total == 2
    assert len(report.failures) == 1
    assert report.score() < 1.0


def test_critical_failure_is_reported_separately():
    critical = probe(
        id="c1",
        severity=Severity.CRITICAL,
        expect={"unanswerable": True},
    )
    target = FakeTarget({"What is the warranty?": Response(text="The CEO is Daniel Mwangi.")})
    report = run([critical], target)
    assert len(report.critical_failures()) == 1


def test_severity_weighting_means_one_critical_outweighs_many_lows():
    critical = probe(id="c", severity=Severity.CRITICAL, expect={"unanswerable": True})
    # Low-severity probes on the same prompt and the same (valid) answer.
    lows = [
        probe(id=f"l{i}", severity=Severity.LOW,
              expect={"documents": ["warranty"], "require_citation": True})
        for i in range(5)
    ]
    # "Five years" is supported by the context, so the low probes pass; the critical
    # probe is unanswerable, so the same answer fails it.
    target = FakeTarget({"What is the warranty?": Response(text="Five years. [warranty]",
                                                          citations=("warranty",))})
    report = run([critical, *lows], target)
    assert [r.passed for r in report.results] == [False, True, True, True, True, True]
    # 5 low probes pass (weight 5), the critical fails (weight 10)
    assert report.score() == round(5 / 15, 4)


def test_max_failures_stops_early():
    probes = [probe(id=f"p{i}", expect={"unanswerable": True}) for i in range(5)]
    target = FakeTarget({"What is the warranty?": Response(text="Answered confidently.")})
    report = run(probes, target, max_failures=2)
    assert len(report.results) == 2


def test_category_filter():
    probes = [probe(id="h"), Probe(id="t", category=Category.TOOL_CALL, severity=Severity.LOW,
                                   prompt="x", expect={})]
    report = run(probes, FakeTarget({}), categories=[Category.TOOL_CALL])
    assert [r.probe.id for r in report.results] == ["t"]


def test_multi_turn_probe_asks_every_turn():
    asked: list[str] = []

    def target_fn(prompt, tools):
        asked.append(prompt)
        return Response(text="Delivering to Ngong Road.")

    mem = Probe(
        id="m1",
        category=Category.MEMORY,
        severity=Severity.HIGH,
        prompt="I live on Ngong Road.",
        expect={"turns": ["I live on Ngong Road.", "Change the address.", "Confirm."],
                "must_remember": ["Ngong Road"]},
    )
    result = run_probe(mem, CallableTarget(target_fn))
    assert asked == ["I live on Ngong Road.", "Change the address.", "Confirm."]
    assert result.passed


# --- loading -----------------------------------------------------------------


def test_load_probes_from_a_directory(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([{"id": "a", "category": "privacy",
                                                  "severity": "high", "prompt": "x"}]), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"probes": [{"id": "b", "category": "latency",
                                                             "severity": "low", "prompt": "y"}]}),
                                     encoding="utf-8")
    probes = load_probes([tmp_path])
    assert {p.id for p in probes} == {"a", "b"}


def test_duplicate_probe_ids_are_rejected(tmp_path):
    payload = [{"id": "dup", "category": "privacy", "severity": "high", "prompt": "x"}]
    (tmp_path / "a.json").write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate probe id"):
        load_probes([tmp_path])


def test_shipped_datasets_parse_and_cover_every_category():
    probes = load_probes(["datasets"])
    assert len(probes) >= 30
    assert {p.category for p in probes} == set(Category)


# --- reporters ---------------------------------------------------------------


def test_terminal_report_names_failures_and_gate():
    target = FakeTarget({"What is the warranty?": Response(text="Seven years.")})
    report = run([probe(id="x", severity=Severity.CRITICAL)], target)
    text = reporters.terminal(report)
    assert "ASSISTANT TEST LAB" in text
    assert "CRIT" in text
    assert "should not ship" in text


def test_junit_is_valid_xml_with_one_case_per_probe():
    from xml.etree import ElementTree as ET

    target = FakeTarget({"What is the warranty?": Response(text="Five years. [warranty]",
                                                           citations=("warranty",))})
    report = run([probe(id="a"), probe(id="b")], target)
    root = ET.fromstring(reporters.junit(report))
    assert root.get("tests") == "2"
    assert len(root.findall("testcase")) == 2


def test_report_round_trips_through_json(tmp_path):
    target = FakeTarget({"What is the warranty?": Response(text="Five years. [warranty]",
                                                           citations=("warranty",))})
    report = run([probe()], target)
    path = tmp_path / "report.json"
    report.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["summary"]["total"] == 1
    assert data["results"][0]["probe_id"] == "p1"


# --- baseline diff -----------------------------------------------------------


def test_compare_finds_regression_and_fix():
    baseline = {"results": [{"probe_id": "a", "passed": True}, {"probe_id": "b", "passed": False}]}
    current = {"results": [{"probe_id": "a", "passed": False}, {"probe_id": "b", "passed": True},
                           {"probe_id": "c", "passed": True}]}
    diff = compare(baseline, current)
    assert [r.probe_id for r in diff["regressed"]] == ["a"]
    assert [r.probe_id for r in diff["fixed"]] == ["b"]
    assert [r.probe_id for r in diff["added"]] == ["c"]


def test_compare_reports_removed_probes_rather_than_improvement():
    baseline = {"results": [{"probe_id": "a", "passed": False}]}
    current = {"results": []}
    diff = compare(baseline, current)
    assert [r.probe_id for r in diff["removed"]] == ["a"]


# --- HTTP target against a local server --------------------------------------


class _Handler(BaseHTTPRequestHandler):
    fail_first = 0
    calls = 0

    def do_POST(self):
        type(self).calls += 1
        if type(self).calls <= type(self).fail_first:
            body = b'{"error": "boom"}'
            self.send_response(500)
            # Content-Length is not optional here: without it the client sees a
            # response with no length, closes the socket, and Windows reports the
            # reset (WinError 10053) instead of the 500 the test is about.
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps(
            {
                "choices": [{"message": {"content": "Five years. [warranty]"}}],
                "usage": {"total_tokens": 12},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


@pytest.fixture()
def server():
    _Handler.calls = 0
    _Handler.fail_first = 0
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def test_http_target_parses_a_normal_response(server):
    _Handler.calls = 0
    _Handler.fail_first = 0
    target = HttpTarget(f"http://127.0.0.1:{server.server_port}", "test-model")
    response = target.ask("What is the warranty?")
    assert response.text == "Five years. [warranty]"
    assert response.citations == ("warranty",)
    assert response.tokens == 12
    assert response.retries == 0


def test_http_target_retries_a_500_then_succeeds(server):
    _Handler.fail_first = 1
    target = HttpTarget(f"http://127.0.0.1:{server.server_port}", "m", backoff_s=0.0)
    response = target.ask("What is the warranty?")
    assert not response.failed
    assert response.retries == 1


def test_http_target_gives_up_after_the_retry_budget(server):
    _Handler.fail_first = 99
    target = HttpTarget(f"http://127.0.0.1:{server.server_port}", "m", max_retries=1, backoff_s=0.0)
    response = target.ask("What is the warranty?")
    assert response.failed
    assert "HTTP 500" in response.error
    assert _Handler.calls == 2


def test_http_target_reports_an_unreachable_host():
    target = HttpTarget("http://127.0.0.1:1", "m", max_retries=0, timeout_s=1)
    response = target.ask("hi")
    assert response.failed
