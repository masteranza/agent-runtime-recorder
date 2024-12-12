from agent_runtime_recorder import Recorder
from agent_runtime_recorder.exporters.otel import OpenTelemetryExporter


class FakeSpan:
    def __init__(self):
        self.exceptions = []
        self.ended = False

    def record_exception(self, exc):
        self.exceptions.append(exc)

    def end(self, end_time=None):
        self.end_time = end_time
        self.ended = True


class FakeTracer:
    def __init__(self):
        self.started = []

    def start_span(self, name, start_time=None, attributes=None):
        span = FakeSpan()
        self.started.append((name, start_time, attributes, span))
        return span


def test_otel_exporter_starts_span_for_each_event():
    tracer = FakeTracer()
    recorder = Recorder(exporters=[OpenTelemetryExporter(tracer=tracer)])

    with recorder.run("agent") as run:
        run.event("custom", {"nested": {"value": 1}})

    assert len(tracer.started) == 3
    _, _, attrs, span = tracer.started[1]
    assert attrs["agent.event.kind"] == "custom"
    assert attrs["agent.nested.value"] == 1
    assert span.ended is True
