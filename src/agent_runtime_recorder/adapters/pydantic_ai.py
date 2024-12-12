from __future__ import annotations

from typing import Any


def instrument_settings(**kwargs: Any) -> Any:
    """Create Pydantic AI OpenTelemetry instrumentation settings.

    Pydantic AI is already OpenTelemetry-native. Use this helper when Pydantic AI is installed,
    then configure `OpenTelemetryExporter` or your preferred OTel backend separately.
    """

    try:
        from pydantic_ai.models.instrumented import InstrumentationSettings
    except ImportError as exc:
        raise RuntimeError(
            "Pydantic AI instrumentation requires the 'pydantic-ai' extra: "
            "pip install 'agent-runtime-recorder[pydantic-ai]'"
        ) from exc
    return InstrumentationSettings(**kwargs)
