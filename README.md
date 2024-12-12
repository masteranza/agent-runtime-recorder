# agent-runtime-recorder

`agent-runtime-recorder` is a small Python library for tracing agent workflows across plain
Python, LangGraph, OpenAI Agents SDK, and Pydantic AI.

It records a framework-neutral timeline of:

- agent runs and nested spans;
- model calls, token usage, and estimated cost;
- tool calls and tool outputs;
- human approval requests and decisions;
- eval scores and custom metrics;
- classified failures;
- exports to OpenTelemetry and Langfuse.

The integration packages are optional. The core library has no runtime dependencies.

## Install

```bash
pip install agent-runtime-recorder
pip install "agent-runtime-recorder[otel,langfuse,langgraph,openai-agents,pydantic-ai]"
```

For local development:

```bash
python -m pip install -e ".[dev]"
pytest
```

## Quick start

```python
from agent_runtime_recorder import Recorder, cost_table, trace

recorder = Recorder(costs=cost_table({"gpt-4.1-mini": (0.40, 1.60)}))

with recorder.run("support-agent", user_id="user-123") as run:
    with run.model_call("gpt-4.1-mini", input_tokens=1200, output_tokens=220):
        pass

    with run.tool_call("lookup_order", input={"order_id": "A100"}) as tool:
        tool.succeed(output={"status": "shipped"})

    approval = run.approval_requested("refund", {"amount": 19.99})
    run.approval_decision(approval.approval_id, approved=True, reviewer="ops@example.com")
    run.eval("resolution_quality", score=0.92)

print(run.summary().total_cost)
print(run.timeline())
```

Function decorator:

```python
from agent_runtime_recorder import Recorder, trace

recorder = Recorder()

@trace(recorder, name="plain-python-task")
def task():
    return "done"
```

## Export to OpenTelemetry

```python
from agent_runtime_recorder import Recorder
from agent_runtime_recorder.exporters.otel import OpenTelemetryExporter

recorder = Recorder(exporters=[OpenTelemetryExporter()])

with recorder.run("agent") as run:
    run.event("custom.step", {"ok": True})
```

`OpenTelemetryExporter` uses the configured global tracer provider by default. Configure any
OTLP-compatible backend with the standard OpenTelemetry Python SDK.

## Export to Langfuse

```python
from agent_runtime_recorder import Recorder
from agent_runtime_recorder.exporters.langfuse import LangfuseExporter

recorder = Recorder(exporters=[LangfuseExporter()])
```

The exporter uses `langfuse.get_client()` unless a client is passed explicitly.

## LangGraph

```python
from agent_runtime_recorder import Recorder
from agent_runtime_recorder.adapters.langgraph import record_stream

recorder = Recorder()

with recorder.run("graph") as run:
    for chunk in record_stream(graph.stream(inputs, stream_mode="debug"), run):
        ...
```

The adapter is deliberately tolerant: it maps common LangGraph stream chunks to generic timeline
events and records unknown payloads as `framework.langgraph.event`.

## OpenAI Agents SDK

```python
from agent_runtime_recorder import Recorder
from agent_runtime_recorder.adapters.openai_agents import RecorderTracingProcessor

recorder = Recorder()
processor = RecorderTracingProcessor(recorder)

# Register the processor using the Agents SDK tracing API for your installed SDK version.
```

The processor follows the OpenAI Agents tracing-processor shape and degrades gracefully when SDK
objects expose different attribute names.

## Pydantic AI

```python
from agent_runtime_recorder import Recorder
from agent_runtime_recorder.adapters.pydantic_ai import instrument_settings

settings = instrument_settings()
# Agent(..., instrument=settings) when Pydantic AI is installed.
```

Pydantic AI is OpenTelemetry-native, so the recommended path is to use
`OpenTelemetryExporter`/standard OTel configuration and pass Pydantic AI instrumentation settings
to your agents.

## Failure classification

Default categories include `rate_limit`, `timeout`, `auth`, `validation`, `tool`, `model`, and
`unknown`. You can register custom classifiers:

```python
from agent_runtime_recorder import FailureClassification

recorder.failure_classifier.add_rule(
    lambda exc, ctx: FailureClassification("dependency", retryable=True)
    if "redis" in str(exc).lower()
    else None
)
```

## Status

This project is intentionally compact and alpha-stage. The core event model is stable enough to
wrap application code today; framework adapters are best-effort shims around APIs that evolve
quickly.
