from __future__ import annotations

from typing import Protocol

from ..events import AgentEvent, RunSummary


class Exporter(Protocol):
    def on_event(self, event: AgentEvent) -> None:
        ...

    def on_run_end(self, summary: RunSummary) -> None:
        ...

    def flush(self) -> None:
        ...
