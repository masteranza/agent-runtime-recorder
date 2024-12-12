from __future__ import annotations

import functools
import time
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, TypeVar
from uuid import uuid4

from .costs import CostTable
from .events import (
    AgentEvent,
    EvalResult,
    EventKind,
    FailureClassification,
    HumanApprovalDecision,
    HumanApprovalRequest,
    RunSummary,
    TokenUsage,
)
from .exporters.base import Exporter
from .failures import FailureClassifier

F = TypeVar("F", bound=Callable[..., Any])

_current_run: ContextVar[Optional["RunRecorder"]] = ContextVar(
    "agent_runtime_recorder_current_run",
    default=None,
)


class Recorder:
    def __init__(
        self,
        exporters: Iterable[Exporter] | None = None,
        costs: CostTable | None = None,
        failure_classifier: FailureClassifier | None = None,
        export_errors: bool = False,
    ) -> None:
        self.exporters = list(exporters or [])
        self.costs = costs or CostTable()
        self.failure_classifier = failure_classifier or FailureClassifier()
        self.export_errors = export_errors
        self.exporter_errors: List[BaseException] = []

    def run(
        self,
        name: str,
        *,
        run_id: str | None = None,
        attributes: Mapping[str, Any] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> "RunRecorder":
        attrs = dict(attributes or {})
        if user_id is not None:
            attrs["user.id"] = user_id
        if session_id is not None:
            attrs["session.id"] = session_id
        return RunRecorder(self, name=name, run_id=run_id or str(uuid4()), attributes=attrs)

    def emit(self, event: AgentEvent) -> None:
        for exporter in self.exporters:
            try:
                exporter.on_event(event)
            except BaseException as exc:
                self.exporter_errors.append(exc)
                if self.export_errors:
                    raise

    def finish(self, summary: RunSummary) -> None:
        for exporter in self.exporters:
            try:
                exporter.on_run_end(summary)
            except BaseException as exc:
                self.exporter_errors.append(exc)
                if self.export_errors:
                    raise

    def flush(self) -> None:
        for exporter in self.exporters:
            try:
                exporter.flush()
            except BaseException as exc:
                self.exporter_errors.append(exc)
                if self.export_errors:
                    raise


class RunRecorder:
    def __init__(
        self,
        recorder: Recorder,
        *,
        name: str,
        run_id: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        self.recorder = recorder
        self.name = name
        self.run_id = run_id
        self.attributes = dict(attributes or {})
        self.events: List[AgentEvent] = []
        self.status = "created"
        self._started_at: float | None = None
        self._ended_at: float | None = None
        self._context_token: Any = None
        self._span_stack: List[str] = []
        self._total_cost = 0.0
        self._usage = TokenUsage()

    def __enter__(self) -> "RunRecorder":
        self.start()
        self._context_token = _current_run.set(self)
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        if exc is not None:
            self.record_failure(exc, context={"kind": "run"})
        self.end(status="failed" if exc else "ok")
        if self._context_token is not None:
            _current_run.reset(self._context_token)
        return False

    async def __aenter__(self) -> "RunRecorder":
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        return self.__exit__(exc_type, exc, tb)

    def start(self) -> None:
        if self.status != "created":
            return
        self.status = "running"
        self._started_at = time.perf_counter()
        self._append(
            EventKind.RUN_START,
            self.name,
            attributes=self.attributes,
        )

    def end(self, *, status: str = "ok") -> None:
        if self.status in {"ok", "failed"}:
            return
        self.status = status
        self._ended_at = time.perf_counter()
        duration = None
        if self._started_at is not None:
            duration = (self._ended_at - self._started_at) * 1000
        self._append(
            EventKind.RUN_END,
            self.name,
            attributes={**self.attributes, "status": status},
            duration_ms=duration,
        )
        self.recorder.finish(self.summary())

    def span(
        self,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
    ) -> "SpanRecorder":
        return SpanRecorder(self, name=name, attributes=attributes, start_kind=EventKind.SPAN_START)

    def model_call(
        self,
        model: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        attributes: Mapping[str, Any] | None = None,
    ) -> "SpanRecorder":
        usage = TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)
        cost = self.recorder.costs.estimate(model, usage)
        attrs = {
            **dict(attributes or {}),
            "model": model,
            "usage": usage.asdict(),
            "cost": cost,
        }
        self._add_usage(usage)
        self._total_cost += cost
        return SpanRecorder(
            self,
            name=model,
            attributes=attrs,
            start_kind=EventKind.MODEL_CALL_START,
            end_kind=EventKind.MODEL_CALL_END,
            failure_context={"kind": "model", "model": model},
        )

    def tool_call(
        self,
        name: str,
        *,
        input: Mapping[str, Any] | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> "SpanRecorder":
        attrs = dict(attributes or {})
        if input is not None:
            attrs["input"] = dict(input)
        return SpanRecorder(
            self,
            name=name,
            attributes=attrs,
            start_kind=EventKind.TOOL_CALL_START,
            end_kind=EventKind.TOOL_CALL_END,
            failure_context={"kind": "tool", "tool": name},
        )

    def event(self, name: str, attributes: Mapping[str, Any] | None = None) -> AgentEvent:
        return self._append(EventKind.CUSTOM, name, attributes=attributes)

    def approval_requested(
        self,
        action: str,
        payload: Mapping[str, Any] | None = None,
        *,
        approval_id: str | None = None,
        requested_by: str | None = None,
    ) -> HumanApprovalRequest:
        request = HumanApprovalRequest(
            approval_id=approval_id or str(uuid4()),
            action=action,
            payload=dict(payload or {}),
            requested_by=requested_by,
        )
        self._append(
            EventKind.HUMAN_APPROVAL_REQUESTED,
            action,
            attributes=request.asdict(),
        )
        return request

    def approval_decision(
        self,
        approval_id: str,
        *,
        approved: bool,
        reviewer: str | None = None,
        reason: str | None = None,
    ) -> HumanApprovalDecision:
        decision = HumanApprovalDecision(
            approval_id=approval_id,
            approved=approved,
            reviewer=reviewer,
            reason=reason,
        )
        self._append(
            EventKind.HUMAN_APPROVAL_DECIDED,
            approval_id,
            attributes=decision.asdict(),
        )
        return decision

    def eval(
        self,
        name: str,
        *,
        score: float | None = None,
        passed: bool | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> EvalResult:
        result = EvalResult(name=name, score=score, passed=passed, details=dict(details or {}))
        self._append(EventKind.EVAL, name, attributes=result.asdict())
        return result

    def record_failure(
        self,
        exc: BaseException,
        *,
        context: Mapping[str, Any] | None = None,
        classification: FailureClassification | None = None,
    ) -> FailureClassification:
        classified = classification or self.recorder.failure_classifier.classify(exc, context)
        attrs: Dict[str, Any] = {
            "exception.type": type(exc).__name__,
            "exception.message": str(exc),
            "classification": classified.asdict(),
        }
        if context:
            attrs["context"] = dict(context)
        self._append(EventKind.FAILURE, classified.category, attributes=attrs, error=str(exc))
        return classified

    def summary(self) -> RunSummary:
        return RunSummary(
            run_id=self.run_id,
            name=self.name,
            status=self.status,
            event_count=len(self.events),
            total_cost=self._total_cost,
            token_usage=self._usage,
            failures=sum(1 for event in self.events if event.kind == EventKind.FAILURE),
            evals=sum(1 for event in self.events if event.kind == EventKind.EVAL),
            approvals_requested=sum(
                1 for event in self.events if event.kind == EventKind.HUMAN_APPROVAL_REQUESTED
            ),
            approvals_approved=sum(
                1
                for event in self.events
                if event.kind == EventKind.HUMAN_APPROVAL_DECIDED
                and bool(event.attributes.get("approved"))
            ),
        )

    def timeline(self) -> List[Dict[str, Any]]:
        return [event.asdict() for event in self.events]

    def _append(
        self,
        kind: EventKind,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
        duration_ms: float | None = None,
        error: str | None = None,
        span_id: str | None = None,
    ) -> AgentEvent:
        event = AgentEvent(
            kind=kind,
            name=name,
            run_id=self.run_id,
            parent_id=self._span_stack[-1] if self._span_stack else None,
            span_id=span_id,
            attributes=dict(attributes or {}),
            duration_ms=duration_ms,
            error=error,
        )
        self.events.append(event)
        self.recorder.emit(event)
        return event

    def _add_usage(self, usage: TokenUsage) -> None:
        self._usage = TokenUsage(
            input_tokens=self._usage.input_tokens + usage.input_tokens,
            output_tokens=self._usage.output_tokens + usage.output_tokens,
        )


class SpanRecorder:
    def __init__(
        self,
        run: RunRecorder,
        *,
        name: str,
        attributes: Mapping[str, Any] | None = None,
        start_kind: EventKind,
        end_kind: EventKind | None = None,
        failure_context: Mapping[str, Any] | None = None,
    ) -> None:
        self.run = run
        self.name = name
        self.attributes = dict(attributes or {})
        self.start_kind = start_kind
        self.end_kind = end_kind or EventKind.SPAN_END
        self.failure_context = dict(failure_context or {})
        self.span_id = str(uuid4())
        self._started_at: float | None = None
        self._ended = False

    def __enter__(self) -> "SpanRecorder":
        self._started_at = time.perf_counter()
        self.run._append(
            self.start_kind,
            self.name,
            attributes=self.attributes,
            span_id=self.span_id,
        )
        self.run._span_stack.append(self.span_id)
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        if exc is not None:
            self.fail(exc)
        self.end(status="failed" if exc else self.attributes.get("status", "ok"))
        return False

    async def __aenter__(self) -> "SpanRecorder":
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        return self.__exit__(exc_type, exc, tb)

    def succeed(self, *, output: Any = None, attributes: Mapping[str, Any] | None = None) -> None:
        self.attributes["status"] = "ok"
        if output is not None:
            self.attributes["output"] = output
        if attributes:
            self.attributes.update(attributes)

    def fail(
        self,
        exc: BaseException,
        *,
        attributes: Mapping[str, Any] | None = None,
    ) -> FailureClassification:
        self.attributes["status"] = "failed"
        if attributes:
            self.attributes.update(attributes)
        return self.run.record_failure(exc, context=self.failure_context)

    def event(self, name: str, attributes: Mapping[str, Any] | None = None) -> AgentEvent:
        return self.run.event(name, attributes)

    def end(self, *, status: Any = "ok") -> None:
        if self._ended:
            return
        self._ended = True
        duration = None
        if self._started_at is not None:
            duration = (time.perf_counter() - self._started_at) * 1000
        self.attributes["status"] = str(status)
        if self.run._span_stack and self.run._span_stack[-1] == self.span_id:
            self.run._span_stack.pop()
        elif self.span_id in self.run._span_stack:
            self.run._span_stack.remove(self.span_id)
        self.run._append(
            self.end_kind,
            self.name,
            attributes=self.attributes,
            duration_ms=duration,
            span_id=self.span_id,
        )


def current_run() -> Optional[RunRecorder]:
    return _current_run.get()


def trace(
    recorder: Recorder,
    *,
    name: str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> Callable[[F], F]:
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            run_name = name or func.__name__
            with recorder.run(run_name, attributes=attributes):
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


def trace_async(
    recorder: Recorder,
    *,
    name: str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> Callable[[F], F]:
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            run_name = name or func.__name__
            async with recorder.run(run_name, attributes=attributes):
                return await func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
