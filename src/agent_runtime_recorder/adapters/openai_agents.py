from __future__ import annotations

import threading
from typing import Any, Dict

from ..recorder import Recorder, RunRecorder, SpanRecorder


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return default


def _export(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return dict(obj)
    export = getattr(obj, "export", None)
    if callable(export):
        try:
            data = export()
            return data if isinstance(data, dict) else {"export": data}
        except Exception as exc:
            return {"export_error": str(exc)}
    return {
        key: value
        for key, value in vars(obj).items()
        if not key.startswith("_")
    } if hasattr(obj, "__dict__") else {"repr": repr(obj)}


class RecorderTracingProcessor:
    """OpenAI Agents SDK tracing processor.

    The Agents SDK calls `on_trace_start`, `on_trace_end`, `on_span_start`, and `on_span_end`
    synchronously. This processor mirrors those callbacks into recorder runs/spans.
    """

    def __init__(self, recorder: Recorder) -> None:
        self.recorder = recorder
        self._lock = threading.RLock()
        self._runs: Dict[str, RunRecorder] = {}
        self._spans: Dict[str, SpanRecorder] = {}

    def on_trace_start(self, trace: Any) -> None:
        with self._lock:
            trace_id = str(_get(trace, "trace_id", "id", default="openai_agents_trace"))
            name = str(_get(trace, "workflow_name", "name", default="Agent workflow"))
            metadata = _get(trace, "metadata", default={}) or {}
            run = self.recorder.run(name, run_id=trace_id, attributes=metadata)
            run.start()
            self._runs[trace_id] = run

    def on_trace_end(self, trace: Any) -> None:
        with self._lock:
            trace_id = str(_get(trace, "trace_id", "id", default="openai_agents_trace"))
            run = self._runs.pop(trace_id, None)
            if run is not None:
                run.end(status="ok")

    def on_span_start(self, span: Any) -> None:
        with self._lock:
            trace_id = str(_get(span, "trace_id", default="openai_agents_trace"))
            run = self._runs.get(trace_id)
            if run is None:
                run = self.recorder.run("OpenAI Agents workflow", run_id=trace_id)
                run.start()
                self._runs[trace_id] = run
            span_id = str(_get(span, "span_id", "id", default=id(span)))
            span_data = _get(span, "span_data", default=None)
            name = str(_get(span_data, "name", "type", default=_get(span, "name", default="span")))
            span_recorder = run.span(name, attributes={"openai_agents": _export(span)})
            span_recorder.__enter__()
            self._spans[span_id] = span_recorder

    def on_span_end(self, span: Any) -> None:
        with self._lock:
            span_id = str(_get(span, "span_id", "id", default=id(span)))
            span_recorder = self._spans.pop(span_id, None)
            if span_recorder is not None:
                span_recorder.attributes["openai_agents"] = _export(span)
                span_recorder.end(status="ok")

    def shutdown(self) -> None:
        self.force_flush()

    def force_flush(self) -> None:
        with self._lock:
            self.recorder.flush()
