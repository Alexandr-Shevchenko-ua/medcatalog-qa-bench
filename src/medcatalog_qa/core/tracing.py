"""OpenTelemetry tracing with JSONL file export and in-memory span collection."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Span, Tracer

from medcatalog_qa.core.contracts import QADecision

_TRACER_EXPORTERS: WeakKeyDictionary[Tracer, JsonlSpanExporter] = WeakKeyDictionary()
_TRACER_PROVIDERS: WeakKeyDictionary[Tracer, TracerProvider] = WeakKeyDictionary()


def _serialize_span(span: ReadableSpan) -> dict[str, Any]:
    ctx = span.get_span_context()
    parent_id = f"{span.parent.span_id:016x}" if span.parent is not None else None
    start_ns = span.start_time or 0
    end_ns = span.end_time or start_ns
    duration_ms = round(max(0, end_ns - start_ns) / 1_000_000.0, 4)

    events = [
        {
            "name": event.name,
            "timestamp_ns": event.timestamp,
            "attributes": dict(event.attributes or {}),
        }
        for event in span.events
    ]

    return {
        "name": span.name,
        "trace_id": f"{ctx.trace_id:032x}" if ctx else "",
        "span_id": f"{ctx.span_id:016x}" if ctx else "",
        "parent_span_id": parent_id,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "duration_ms": duration_ms,
        "status": span.status.status_code.name,
        "attributes": dict(span.attributes or {}),
        "resource": dict(span.resource.attributes) if span.resource else {},
        "events": events,
    }


class JsonlSpanExporter(SpanExporter):
    """OpenTelemetry SpanExporter writing spans to an optional JSONL file and in-memory list."""

    def __init__(
        self,
        output_path: Path | None = None,
        *,
        keep_in_memory: bool = True,
    ) -> None:
        self.output_path = Path(output_path) if output_path is not None else None
        self.keep_in_memory = keep_in_memory
        self.spans: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._shutdown = False

        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self._shutdown:
            return SpanExportResult.FAILURE

        serialized = [_serialize_span(span) for span in spans]
        if not serialized:
            return SpanExportResult.SUCCESS

        with self._lock:
            if self.keep_in_memory:
                self.spans.extend(serialized)
            if self.output_path is not None:
                try:
                    with self.output_path.open("a", encoding="utf-8") as fh:
                        for record in serialized:
                            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                except OSError:
                    return SpanExportResult.FAILURE

        return SpanExportResult.SUCCESS

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()

    def shutdown(self) -> None:
        self._shutdown = True

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def create_tracer(
    service_name: str = "medcatalog-qa-bench",
    jsonl_path: Path | None = None,
) -> Tracer:
    """Create an isolated OpenTelemetry Tracer configured with JsonlSpanExporter."""
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    exporter = JsonlSpanExporter(output_path=jsonl_path, keep_in_memory=True)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer(service_name)
    _TRACER_EXPORTERS[tracer] = exporter
    _TRACER_PROVIDERS[tracer] = provider
    return tracer


def get_exporter(tracer: Tracer) -> JsonlSpanExporter | None:
    """Return the JsonlSpanExporter associated with a tracer created by create_tracer."""
    return _TRACER_EXPORTERS.get(tracer)


def get_recorded_spans(tracer: Tracer) -> list[dict[str, Any]]:
    """Return a shallow copy of in-memory recorded spans for a tracer."""
    exporter = get_exporter(tracer)
    if exporter is None:
        return []
    with exporter._lock:
        return list(exporter.spans)


def record_decision_attributes(span: Span, decision: QADecision) -> None:
    """Populate standard case attributes on an active span from a QADecision."""
    span.set_attribute("item_id", decision.item_id)
    span.set_attribute("stage_used", decision.stage_used)
    span.set_attribute("provider", decision.provider_name)
    span.set_attribute("model_id", decision.model_id)
    span.set_attribute("route", decision.route.value)
    span.set_attribute("latency_ms", round(decision.latency_ms, 4))
    span.set_attribute("est_usd", round(decision.estimated_cost_usd, 8))
    span.set_attribute("parse_failed", decision.parse_failed)
    span.set_attribute("input_tokens", decision.input_tokens)
    span.set_attribute("output_tokens", decision.output_tokens)
    span.set_attribute("medcatalog.input_tokens", decision.input_tokens)
    span.set_attribute("medcatalog.output_tokens", decision.output_tokens)


@contextmanager
def trace_case(
    tracer: Tracer,
    item_id: str,
    *,
    stage_used: str = "",
    provider: str = "",
    model_id: str = "",
    route: str = "",
    latency_ms: float | None = None,
    est_usd: float = 0.0,
    parse_failed: bool = False,
) -> Iterator[Span]:
    """Context manager emitting an OpenTelemetry span for a single QA benchmark case."""
    start = time.perf_counter()
    with tracer.start_as_current_span("medcatalog.qa.case") as span:
        span.set_attribute("item_id", item_id)
        if stage_used:
            span.set_attribute("stage_used", stage_used)
        if provider:
            span.set_attribute("provider", provider)
        if model_id:
            span.set_attribute("model_id", model_id)
        if route:
            span.set_attribute("route", route)
        if latency_ms is not None:
            span.set_attribute("latency_ms", round(latency_ms, 4))
        span.set_attribute("est_usd", round(est_usd, 8))
        span.set_attribute("parse_failed", parse_failed)
        try:
            yield span
        finally:
            if latency_ms is None:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                # Populate elapsed latency unless the caller wrote an explicit non-zero value.
                attrs = getattr(span, "attributes", None)
                if not attrs or "latency_ms" not in attrs:
                    span.set_attribute("latency_ms", round(elapsed_ms, 4))
