from agent_runtime_recorder import Recorder
from agent_runtime_recorder.adapters.langgraph import record_stream


def fake_langgraph_stream():
    yield ("updates", {"node": "plan"})
    yield ("updates", {"node": "act"})


recorder = Recorder()

with recorder.run("langgraph-demo") as run:
    for _chunk in record_stream(fake_langgraph_stream(), run):
        pass

print(run.timeline())
