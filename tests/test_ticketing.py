from concurrent.futures import ThreadPoolExecutor

import pytest

from agentic_mcp.models import ExecutionStatus, ToolCall
from agentic_mcp.orchestrator import AgenticOrchestrator
from agentic_mcp.registry import MCPToolRegistry
from agentic_mcp.ticketing import (
    HoldSeatsArgs,
    InMemoryTicketStore,
    TicketingError,
    demo_catalog,
    register_ticketing_tools,
)
from agentic_mcp.ticketing_evals import (
    EvalScenario,
    EvalStep,
    FakeClock,
    default_scenarios,
    run_ticketing_evals,
)


@pytest.fixture
def registry():
    reg = MCPToolRegistry()
    register_ticketing_tools(reg, InMemoryTicketStore(demo_catalog(), clock=FakeClock()))
    return reg


async def test_default_eval_suite_passes_fully():
    report = await run_ticketing_evals()
    assert report.total == len(default_scenarios()) >= 10
    assert report.pass_rate == 1.0, report.summary()


async def test_eval_harness_reports_regressions():
    wrong = [
        EvalScenario("expects_error_but_succeeds", [
            EvalStep("check_availability", {"event_id": "evt_dxb_concert"}, expect_error="EVENT_NOT_FOUND"),
        ]),
        EvalScenario("output_check_fails", [
            EvalStep("search_events", {"city": "Dubai"}, check=lambda out: len(out) == 99),
        ]),
        EvalScenario("ok", [EvalStep("search_events", {"city": "Riyadh"}, check=lambda out: len(out) == 1)]),
    ]
    report = await run_ticketing_evals(wrong)
    assert (report.passed, report.total) == (1, 3)
    assert report.pass_rate == pytest.approx(1 / 3)
    assert "expected error EVENT_NOT_FOUND" in report.results[0].failures[0]
    assert "pass rate: 1/3" in report.summary()


def test_tools_publish_strict_json_schemas(registry):
    tools = {t.name: t for t in registry.list_tools()}
    assert set(tools) == {"search_events", "check_availability", "hold_seats", "release_hold"}
    hold_schema = tools["hold_seats"].parameters_schema
    assert hold_schema["additionalProperties"] is False
    assert set(hold_schema["required"]) == {"event_id", "tier", "quantity", "idempotency_key"}
    assert hold_schema["properties"]["quantity"]["maximum"] == 10


async def test_validation_errors_do_not_echo_input(registry):
    secret = "<script>alert(1)</script>"
    res = await registry.execute_tool(ToolCall(
        call_id="c1", tool_name="hold_seats",
        arguments={"event_id": "evt_dxb_concert", "tier": "vip", "quantity": 1, "idempotency_key": secret},
    ))
    assert res.success is False
    assert "INVALID_ARGUMENTS" in res.error and "idempotency_key" in res.error
    assert secret not in res.error


async def test_missing_required_argument_is_reported_by_field(registry):
    res = await registry.execute_tool(ToolCall(call_id="c2", tool_name="search_events", arguments={}))
    assert res.success is False
    assert "city: Field required" in res.error


def test_concurrent_holds_never_oversell():
    store = InMemoryTicketStore(demo_catalog(), clock=FakeClock())

    def attempt(i: int) -> bool:
        try:
            store.hold(HoldSeatsArgs(event_id="evt_dxb_concert", tier="vip", quantity=1, idempotency_key=f"race-key-{i:03d}"))
            return True
        except TicketingError as exc:
            assert exc.code == "INSUFFICIENT_INVENTORY"
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        wins = sum(pool.map(attempt, range(20)))
    assert wins == 4  # vip capacity


async def test_orchestrator_drives_search_then_hold(registry):
    def planner(prompt, steps):
        if not steps:
            return {"thought": "Find concerts in Dubai.", "final_output": None, "tool_calls": [
                ToolCall(call_id="s1", tool_name="search_events", arguments={"city": "Dubai", "category": "concert"})]}
        if len(steps) == 1:
            event_id = steps[0].tool_results[0].output[0]["event_id"]
            return {"thought": "Hold two VIP seats.", "final_output": None, "tool_calls": [
                ToolCall(call_id="h1", tool_name="hold_seats", arguments={
                    "event_id": event_id, "tier": "vip", "quantity": 2, "idempotency_key": "agent-run-0001"})]}
        hold = steps[-1].tool_results[0].output
        return {"thought": "Done.", "tool_calls": [], "final_output": f"Held {hold['quantity']} until {hold['expires_at']}"}

    response = await AgenticOrchestrator(registry=registry, planner_fn=planner).run("2 VIP concert tickets in Dubai")
    assert response.status == ExecutionStatus.COMPLETED
    assert response.total_steps == 3
    assert response.final_output.startswith("Held 2 until 2027-01-01T00:05:00")
