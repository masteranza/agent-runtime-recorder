from agent_runtime_recorder import Recorder, cost_table


recorder = Recorder(costs=cost_table({"example-model": (0.20, 0.80)}))

with recorder.run("plain-python-agent", user_id="demo-user") as run:
    with run.model_call("example-model", input_tokens=400, output_tokens=120):
        pass

    with run.tool_call("lookup_customer", input={"customer_id": "cus_123"}) as tool:
        tool.succeed(output={"tier": "enterprise"})

    approval = run.approval_requested("send_invoice", {"amount": 1200})
    run.approval_decision(approval.approval_id, approved=True, reviewer="finance@example.com")
    run.eval("answer_quality", score=0.95, passed=True)

print(run.summary().asdict())
