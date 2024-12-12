from agent_runtime_recorder import Recorder
from agent_runtime_recorder.exporters.otel import OpenTelemetryExporter


recorder = Recorder(exporters=[OpenTelemetryExporter()])

with recorder.run("otel-demo") as run:
    run.event("step", {"message": "configure an OpenTelemetry exporter to send this elsewhere"})

recorder.flush()
