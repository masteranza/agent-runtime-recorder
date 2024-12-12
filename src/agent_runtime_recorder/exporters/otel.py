from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Mapping

from ..events import AgentEvent, RunSummary


def _ns(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1_000_000_000)


def _flatten(prefix: str, value: Any, out: Dict[str, Any]) -> None:
    if value is None or isinstance(value, (str, bool, int, float)):
        out[prefix] = value
    elif isinstance(value, Mapping):
        for key, nested in value.items():
            _flatten(f"{prefix}.{key}", nested, out)
    else:
        out[prefix] = json.dumps(value, default=str, sort_keys=True)


def _attributes(event: AgentEvent) -> Dict[str, Any]:
    attrs: Dict[str, Any] = {
        "agent.run_id": event.run_id,
        "agent.event_id": event.event_id,
        "agent.event.kind": event.kind.value,
    }
    if event.parent_id:
        attrs["agent.parent_id"] = event.parent_id
    if event.span_id:
        attrs["agent.span_id"] = event.span_id
    if event.error:
        attrs["error.message"] = event.error
    for key, value in event.attributes.items():
        _flatten(f"agent.{key}", value, attrs)
    return attrs


class OpenTelemetryExporter:
    """Export recorder events as OpenTelemetry spans.

    The exporter intentionally depends on the configured global OpenTelemetry provider. Configure
    OTLP, Jaeger, console, or any other backend through the standard OpenTelemetry Python SDK.
    """

    def __init__(self, tracer: Any = None, instrumentation_name: str = "agent-runtime-recorder"):
        if tracer is None:
            try:
                from opentelemetry import trace as otel_trace
            except ImportError as exc:
                raise RuntimeError(
                    "OpenTelemetryExporter requires the 'otel' extra: "
                    "pip install 'agent-runtime-recorder[otel]'"
                ) from exc
            tracer = otel_trace.get_tracer(instrumentation_name)
        self.tracer = tracer

    def on_event(self, event: AgentEvent) -> None:
        start_time = _ns(event.timestamp)
        end_time = start_time
        if event.duration_ms is not None:
            end_time += int(event.duration_ms * 1_000_000)
        span = self.tracer.start_span(
            f"{event.kind.value}:{event.name}",
            start_time=start_time,
            attributes=_attributes(event),
        )
        if event.error:
            span.record_exception(Exception(event.error))
        span.end(end_time=end_time)

    def on_run_end(self, summary: RunSummary) -> None:
        return None

    def flush(self) -> None:
        provider = getattr(self.tracer, "tracer_provider", None)
        force_flush = getattr(provider, "force_flush", None)
        if callable(force_flush):
            force_flush()
