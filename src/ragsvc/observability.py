"""OpenTelemetry spans and Prometheus metrics."""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

tracer = trace.get_tracer("ragsvc")


class Metrics:
    """One registry per app instance (keeps tests independent)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("rag_requests_total", "Requests", ["endpoint", "status"], registry=self.registry)
        self.stage = Histogram("rag_stage_seconds", "Pipeline stage latency", ["stage"], registry=self.registry,
                               buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
        self.flagged = Counter("rag_flagged_chunks_total", "Chunks dropped by the injection guard", registry=self.registry)
        self.ungrounded = Counter("rag_ungrounded_answers_total", "Answers failing the grounding check", registry=self.registry)

    def render(self) -> bytes:
        return generate_latest(self.registry)


@contextmanager
def timed(metrics: Metrics, stage: str, **attrs: object) -> Iterator[None]:
    """Span + latency histogram for one pipeline stage."""
    t0 = time.perf_counter()
    with tracer.start_as_current_span(f"rag.{stage}") as span:
        for k, v in attrs.items():
            span.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else str(v))
        try:
            yield
        finally:
            metrics.stage.labels(stage).observe(time.perf_counter() - t0)
