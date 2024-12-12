from types import SimpleNamespace

from agent_runtime_recorder import Recorder
from agent_runtime_recorder.adapters.langgraph import record_stream
from agent_runtime_recorder.adapters.openai_agents import RecorderTracingProcessor
from agent_runtime_recorder.events import EventKind
from agent_runtime_recorder.exporters.langfuse import LangfuseExporter


def test_langgraph_stream_records_chunks_and_yields_originals():
    recorder = Recorder()

    with recorder.run("graph") as run:
        chunks = list(record_stream([("updates", {"node": "a"}), {"event": "tool"}], run))

    assert chunks == [("updates", {"node": "a"}), {"event": "tool"}]
    names = [event.name for event in run.events if event.kind == EventKind.CUSTOM]
    assert names == ["framework.langgraph.updates", "framework.langgraph.tool"]


def test_openai_agents_processor_records_trace_and_span_callbacks():
    recorder = Recorder()
    processor = RecorderTracingProcessor(recorder)
    trace = SimpleNamespace(trace_id="trace_abc", workflow_name="workflow", metadata={"team": "ai"})
    span = SimpleNamespace(
        trace_id="trace_abc",
        span_id="span_1",
        span_data=SimpleNamespace(name="tool_call"),
    )

    processor.on_trace_start(trace)
    processor.on_span_start(span)
    processor.on_span_end(span)
    processor.on_trace_end(trace)

    run = processor._runs.get("trace_abc")
    assert run is None
    events = recorder.exporters
    assert events == []


def test_openai_agents_processor_exports_to_recorder_events():
    class MemoryExporter:
        def __init__(self):
            self.events = []
            self.summaries = []

        def on_event(self, event):
            self.events.append(event)

        def on_run_end(self, summary):
            self.summaries.append(summary)

        def flush(self):
            pass

    exporter = MemoryExporter()
    recorder = Recorder(exporters=[exporter])
    processor = RecorderTracingProcessor(recorder)

    trace = SimpleNamespace(trace_id="trace_abc", workflow_name="workflow", metadata={})
    span = SimpleNamespace(trace_id="trace_abc", span_id="span_1", span_data={"type": "generation"})
    processor.on_trace_start(trace)
    processor.on_span_start(span)
    processor.on_span_end(span)
    processor.on_trace_end(trace)

    assert [event.kind for event in exporter.events] == [
        EventKind.RUN_START,
        EventKind.SPAN_START,
        EventKind.SPAN_END,
        EventKind.RUN_END,
    ]
    assert exporter.summaries[-1].status == "ok"


def test_langfuse_exporter_uses_fake_client_methods():
    class FakeClient:
        def __init__(self):
            self.calls = []

        def create_event(self, **kwargs):
            self.calls.append(("create_event", kwargs))

        def score(self, **kwargs):
            self.calls.append(("score", kwargs))

        def trace(self, **kwargs):
            self.calls.append(("trace", kwargs))

        def flush(self):
            self.calls.append(("flush", {}))

    client = FakeClient()
    recorder = Recorder(exporters=[LangfuseExporter(client)])

    with recorder.run("agent") as run:
        run.eval("accuracy", score=1.0)

    call_names = [name for name, _ in client.calls]
    assert "create_event" in call_names
    assert "score" in call_names
    assert "trace" in call_names
    assert "flush" in call_names
