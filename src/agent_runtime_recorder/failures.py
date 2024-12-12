from __future__ import annotations

import asyncio
import re
import socket
from typing import Any, Callable, List, Mapping, Optional

from .events import FailureClassification

Rule = Callable[[BaseException, Mapping[str, Any]], Optional[FailureClassification]]


class FailureClassifier:
    def __init__(self) -> None:
        self._rules: List[Rule] = [
            self._timeout_rule,
            self._auth_rule,
            self._rate_limit_rule,
            self._validation_rule,
            self._tool_rule,
            self._model_rule,
        ]

    def add_rule(self, rule: Rule) -> None:
        self._rules.insert(0, rule)

    def classify(
        self,
        exc: BaseException,
        context: Mapping[str, Any] | None = None,
    ) -> FailureClassification:
        ctx = context or {}
        for rule in self._rules:
            result = rule(exc, ctx)
            if result is not None:
                return result
        return FailureClassification("unknown", retryable=False, reason=str(exc) or type(exc).__name__)

    @staticmethod
    def _timeout_rule(
        exc: BaseException,
        context: Mapping[str, Any],
    ) -> Optional[FailureClassification]:
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, socket.timeout)):
            return FailureClassification("timeout", retryable=True, reason=str(exc) or "timeout")
        if re.search(r"\b(timeout|timed out|deadline)\b", str(exc), re.I):
            return FailureClassification("timeout", retryable=True, reason=str(exc))
        return None

    @staticmethod
    def _auth_rule(
        exc: BaseException,
        context: Mapping[str, Any],
    ) -> Optional[FailureClassification]:
        text = f"{type(exc).__name__} {exc}"
        if re.search(r"\b(unauthorized|forbidden|permission|api[_ -]?key|401|403)\b", text, re.I):
            return FailureClassification("auth", retryable=False, reason=str(exc))
        return None

    @staticmethod
    def _rate_limit_rule(
        exc: BaseException,
        context: Mapping[str, Any],
    ) -> Optional[FailureClassification]:
        text = f"{type(exc).__name__} {exc}"
        if re.search(r"\b(rate limit|too many requests|quota|429)\b", text, re.I):
            return FailureClassification("rate_limit", retryable=True, reason=str(exc))
        return None

    @staticmethod
    def _validation_rule(
        exc: BaseException,
        context: Mapping[str, Any],
    ) -> Optional[FailureClassification]:
        text = type(exc).__name__
        if "validation" in text.lower() or isinstance(exc, (ValueError, TypeError)):
            return FailureClassification("validation", retryable=False, reason=str(exc))
        return None

    @staticmethod
    def _tool_rule(
        exc: BaseException,
        context: Mapping[str, Any],
    ) -> Optional[FailureClassification]:
        if context.get("kind") == "tool":
            return FailureClassification("tool", retryable=bool(context.get("retryable")), reason=str(exc))
        return None

    @staticmethod
    def _model_rule(
        exc: BaseException,
        context: Mapping[str, Any],
    ) -> Optional[FailureClassification]:
        if context.get("kind") == "model":
            return FailureClassification("model", retryable=bool(context.get("retryable")), reason=str(exc))
        return None
