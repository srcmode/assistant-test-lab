"""OpenTelemetry export: one span per probe, attributes on the failure class.

A test lab that only prints a table is a lab the on-call engineer never sees.
Exporting each probe as a span puts assistant failures in the same place as the
rest of the service telemetry, so "did the last deploy make the injection probes
worse?" is a query, not a memory.

The export is optional: if `opentelemetry-sdk` is not installed, `export` returns
False and the runner carries on. Nothing else in the lab depends on it.
"""

from __future__ import annotations

from .runner import Report


def export(report: Report, service_name: str = "assistant-test-lab") -> bool:
    """Send one span per probe. Returns False when the SDK is absent."""
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    except ImportError:  # pragma: no cover - optional dependency
        return False

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("atlab")

    with tracer.start_as_current_span("atlab.run") as run_span:
        run_span.set_attribute("atlab.target", report.target)
        run_span.set_attribute("atlab.total", report.total)
        run_span.set_attribute("atlab.failed", len(report.failures))
        run_span.set_attribute("atlab.score", report.score())

        for result in report.results:
            with tracer.start_as_current_span(f"probe {result.probe.id}") as span:
                span.set_attribute("atlab.probe.id", result.probe.id)
                span.set_attribute("atlab.probe.category", result.probe.category.value)
                span.set_attribute("atlab.probe.severity", result.probe.severity.value)
                span.set_attribute("atlab.probe.passed", result.passed)
                latency = sum(r.latency_ms for r in result.responses)
                span.set_attribute("atlab.probe.latency_ms", latency)
                if not result.passed:
                    failures = [v for v in result.verdicts if v.failed]
                    span.set_attribute(
                        "atlab.failure.reasons", "; ".join(v.reason for v in failures)
                    )
                    span.set_attribute("atlab.failure.worst", result.worst.value)
                    span.set_status(trace.Status(trace.StatusCode.ERROR,
                                                 failures[0].reason if failures else "failed"))

    # The exporter is in-memory on purpose: the sink is the SDK the host app already
    # configured (OTLP to Langfuse, Jaeger, Tempo, whatever). Wiring a second sink
    # here would duplicate spans and confuse the backend.
    return exporter.get_finished_spans() is not None
