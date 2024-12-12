import asyncio

import pytest

from agent_runtime_recorder import Recorder, cost_table, current_run, trace, trace_async
from agent_runtime_recorder.events import EventKind


class MemoryExporter:
    def __init__(self):
        self.events = []
        self.summaries = []
        self.flushed = False

    def on_event(self, event):
        self.events.append(event)

    def on_run_end(self, summary):
        self.summaries.append(summary)

    def flush(self):
        self.flushed = True


def test_records_run_timeline_costs_approvals_and_evals():
    exporter = MemoryExporter()
    recorder = Recorder(
        exporters=[exporter],
        costs=cost_table({"model-a": (1.0, 3.0)}),
    )

    with recorder.run("agent", user_id="u1") as run:
        with run.model_call("model-a", input_tokens=1_000, output_tokens=2_000):
            pass
        with run.tool_call("lookup", input={"id": "1"}) as tool:
            tool.succeed(output={"ok": True})
        approval = run.approval_requested("deploy", {"service": "api"})
        run.approval_decision(approval.approval_id, approved=True, reviewer="ops")
        run.eval("quality", score=0.9, passed=True)

    summary = run.summary()
    assert summary.status == "ok"
    assert summary.total_cost == pytest.approx(0.007)
    assert summary.token_usage.input_tokens == 1_000
    assert summary.token_usage.output_tokens == 2_000
    assert summary.approvals_requested == 1
    assert summary.approvals_approved == 1
    assert summary.evals == 1
    assert exporter.summaries[-1] == summary
    assert [event.kind for event in run.events][0] == EventKind.RUN_START
    assert [event.kind for event in run.events][-1] == EventKind.RUN_END


def test_failure_classification_is_recorded_and_exception_propagates():
    recorder = Recorder()

    with pytest.raises(TimeoutError):
        with recorder.run("agent") as run:
            raise TimeoutError("deadline")

    summary = run.summary()
    failure = [event for event in run.events if event.kind == EventKind.FAILURE][0]
    assert summary.status == "failed"
    assert summary.failures == 1
    assert failure.attributes["classification"]["category"] == "timeout"
    assert failure.attributes["classification"]["retryable"] is True


def test_trace_decorator_sets_current_run():
    recorder = Recorder()
    seen = []

    @trace(recorder, name="decorated")
    def work():
        seen.append(current_run().name)
        current_run().event("inside")
        return 42

    assert work() == 42
    assert seen == ["decorated"]


def test_trace_async_decorator_sets_current_run():
    recorder = Recorder()

    @trace_async(recorder)
    async def work():
        current_run().event("inside")
        return "ok"

    assert asyncio.run(work()) == "ok"
