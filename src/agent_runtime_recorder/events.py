from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Mapping, Optional
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class EventKind(str, Enum):
    RUN_START = "run.start"
    RUN_END = "run.end"
    SPAN_START = "span.start"
    SPAN_END = "span.end"
    MODEL_CALL_START = "model_call.start"
    MODEL_CALL_END = "model_call.end"
    TOOL_CALL_START = "tool_call.start"
    TOOL_CALL_END = "tool_call.end"
    HUMAN_APPROVAL_REQUESTED = "human_approval.requested"
    HUMAN_APPROVAL_DECIDED = "human_approval.decided"
    EVAL = "eval"
    FAILURE = "failure"
    CUSTOM = "custom"


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        total = self.total_tokens or self.input_tokens + self.output_tokens
        object.__setattr__(self, "total_tokens", total)

    def asdict(self) -> Dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True)
class FailureClassification:
    category: str
    retryable: bool = False
    reason: Optional[str] = None
    severity: str = "error"

    def asdict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "retryable": self.retryable,
            "reason": self.reason,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class HumanApprovalRequest:
    approval_id: str
    action: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    requested_by: Optional[str] = None

    def asdict(self) -> Dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "action": self.action,
            "payload": dict(self.payload),
            "requested_by": self.requested_by,
        }


@dataclass(frozen=True)
class HumanApprovalDecision:
    approval_id: str
    approved: bool
    reviewer: Optional[str] = None
    reason: Optional[str] = None

    def asdict(self) -> Dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "approved": self.approved,
            "reviewer": self.reviewer,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class EvalResult:
    name: str
    score: Optional[float] = None
    passed: Optional[bool] = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def asdict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "score": self.score,
            "passed": self.passed,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class AgentEvent:
    kind: EventKind
    name: str
    run_id: str
    event_id: str = field(default_factory=lambda: str(uuid4()))
    parent_id: Optional[str] = None
    span_id: Optional[str] = None
    timestamp: datetime = field(default_factory=utc_now)
    attributes: Mapping[str, Any] = field(default_factory=dict)
    duration_ms: Optional[float] = None
    error: Optional[str] = None

    def asdict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "kind": self.kind.value,
            "name": self.name,
            "run_id": self.run_id,
            "parent_id": self.parent_id,
            "span_id": self.span_id,
            "timestamp": self.timestamp.isoformat(),
            "attributes": dict(self.attributes),
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    name: str
    status: str
    event_count: int
    total_cost: float
    token_usage: TokenUsage
    failures: int
    evals: int
    approvals_requested: int
    approvals_approved: int

    def asdict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "name": self.name,
            "status": self.status,
            "event_count": self.event_count,
            "total_cost": self.total_cost,
            "token_usage": self.token_usage.asdict(),
            "failures": self.failures,
            "evals": self.evals,
            "approvals_requested": self.approvals_requested,
            "approvals_approved": self.approvals_approved,
        }
