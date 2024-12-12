from __future__ import annotations

from typing import Any, List

from ..events import AgentEvent, EventKind, RunSummary


class LangfuseExporter:
    """Best-effort Langfuse SDK integration.

    Langfuse's Python SDK has evolved across major versions. This exporter supports the common
    client shapes by duck-typing `trace`, `event`, `create_event`, `score`, and `flush`. If a method
    is not available, events remain buffered and can still be inspected in tests.
    """

    def __init__(self, client: Any = None, *, flush_on_run_end: bool = True) -> None:
        if client is None:
            try:
                from langfuse import get_client
            except ImportError as exc:
                raise RuntimeError(
                    "LangfuseExporter requires the 'langfuse' extra: "
                    "pip install 'agent-runtime-recorder[langfuse]'"
                ) from exc
            client = get_client()
        self.client = client
        self.flush_on_run_end = flush_on_run_end
        self.buffer: List[AgentEvent] = []

    def on_event(self, event: AgentEvent) -> None:
        self.buffer.append(event)
        payload = event.asdict()
        if event.kind == EventKind.EVAL:
            self._send_score(event)
        self._call_first(
            ("create_event", "event"),
            trace_id=event.run_id,
            name=f"{event.kind.value}:{event.name}",
            metadata=payload,
        )

    def on_run_end(self, summary: RunSummary) -> None:
        metadata = summary.asdict()
        trace = self._call_first(
            ("trace", "create_trace"),
            id=summary.run_id,
            name=summary.name,
            metadata=metadata,
        )
        if trace is not None and hasattr(trace, "update"):
            trace.update(metadata=metadata)
        if self.flush_on_run_end:
            self.flush()

    def flush(self) -> None:
        flush = getattr(self.client, "flush", None)
        if callable(flush):
            flush()

    def _send_score(self, event: AgentEvent) -> None:
        score = event.attributes.get("score")
        if score is None:
            return
        self._call_first(
            ("score", "create_score"),
            trace_id=event.run_id,
            name=str(event.attributes.get("name", event.name)),
            value=score,
            comment=str(event.attributes.get("details", "")),
        )

    def _call_first(self, names: tuple[str, ...], **kwargs: Any) -> Any:
        for name in names:
            method = getattr(self.client, name, None)
            if callable(method):
                try:
                    return method(**kwargs)
                except TypeError:
                    continue
        return None
