"""Agent-style eval suite for the ticketing MCP tool pack.

Each scenario is a scripted trajectory of tool calls, the way an LLM agent
would issue them, dispatched through :class:`MCPToolRegistry`. Every step states
the outcome a correct integration must produce (success plus an optional output
check, or a specific error code). The suite reports a pass rate so it can gate
CI or compare tool-pack revisions.

Run it directly: ``python -m agentic_mcp.ticketing_evals``
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Union

from agentic_mcp.models import ToolCall
from agentic_mcp.registry import MCPToolRegistry
from agentic_mcp.ticketing import InMemoryTicketStore, demo_catalog, register_ticketing_tools

Args = Union[Dict[str, Any], Callable[[List[Any]], Dict[str, Any]]]


class FakeClock:
    def __init__(self, start: Optional[datetime] = None):
        self.now = start or datetime(2027, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


@dataclass
class EvalStep:
    tool: str
    args: Args = field(default_factory=dict)  # dict, or fn(previous outputs) -> dict
    expect_error: Optional[str] = None  # error code expected; None means success expected
    check: Optional[Callable[[Any], bool]] = None
    advance_seconds: int = 0  # move the clock forward before this call


@dataclass
class EvalScenario:
    name: str
    steps: List[EvalStep]


@dataclass
class ScenarioResult:
    name: str
    passed: bool
    failures: List[str] = field(default_factory=list)


@dataclass
class EvalReport:
    results: List[ScenarioResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def summary(self) -> str:
        lines = [f"{'PASS' if r.passed else 'FAIL'}  {r.name}" + (f"  -> {r.failures}" if r.failures else "")
                 for r in self.results]
        lines.append(f"pass rate: {self.passed}/{self.total} ({self.pass_rate:.0%})")
        return "\n".join(lines)


async def run_scenario(scenario: EvalScenario) -> ScenarioResult:
    clock = FakeClock()
    registry = MCPToolRegistry()
    register_ticketing_tools(registry, InMemoryTicketStore(demo_catalog(), clock=clock))
    outputs: List[Any] = []
    failures: List[str] = []

    for i, step in enumerate(scenario.steps, start=1):
        clock.advance(step.advance_seconds)
        args = step.args(outputs) if callable(step.args) else step.args
        result = await registry.execute_tool(ToolCall(call_id=f"{scenario.name}-{i}", tool_name=step.tool, arguments=args))
        outputs.append(result.output)
        label = f"step {i} ({step.tool})"
        if step.expect_error is not None:
            if result.success or step.expect_error not in (result.error or ""):
                failures.append(f"{label}: expected error {step.expect_error}, got {result.error or 'success'}")
        elif not result.success:
            failures.append(f"{label}: unexpected error {result.error}")
        elif step.check is not None and not step.check(result.output):
            failures.append(f"{label}: output check failed: {result.output}")
        if failures:
            break  # later steps depend on earlier outputs

    return ScenarioResult(name=scenario.name, passed=not failures, failures=failures)


async def run_ticketing_evals(scenarios: Optional[List[EvalScenario]] = None) -> EvalReport:
    return EvalReport(results=[await run_scenario(s) for s in (scenarios or default_scenarios())])


def _avail(event_id: str, tier: str, expected: int) -> EvalStep:
    return EvalStep("check_availability", {"event_id": event_id, "tier": tier},
                    check=lambda out: out["tiers"][0]["available"] == expected)


def _hold(qty: int, key: str, ttl: int = 300, **kw: Any) -> EvalStep:
    args = {"event_id": "evt_dxb_concert", "tier": "vip", "quantity": qty, "idempotency_key": key, "ttl_seconds": ttl}
    return EvalStep("hold_seats", args, **kw)


def _hold_id(index: int) -> Callable[[List[Any]], Dict[str, Any]]:
    return lambda outs: {"hold_id": outs[index]["hold_id"]}


def default_scenarios() -> List[EvalScenario]:
    return [
        EvalScenario("search_by_city_and_category", [
            EvalStep("search_events", {"city": "Dubai", "category": "concert"},
                     check=lambda out: [e["event_id"] for e in out] == ["evt_dxb_concert"]),
        ]),
        EvalScenario("search_date_window_case_insensitive", [
            EvalStep("search_events", {"city": "  dubai ", "date_from": "2027-01-16", "date_to": "2027-01-31"},
                     check=lambda out: [e["event_id"] for e in out] == ["evt_dxb_comedy"]),
        ]),
        EvalScenario("availability_lists_every_tier", [
            EvalStep("check_availability", {"event_id": "evt_dxb_concert"},
                     check=lambda out: {t["tier"]: t["available"] for t in out["tiers"]} == {"general": 100, "vip": 4}),
        ]),
        EvalScenario("hold_reduces_availability", [
            _hold(3, "order-0001", check=lambda out: out["status"] == "ACTIVE" and out["replayed"] is False),
            _avail("evt_dxb_concert", "vip", 1),
        ]),
        EvalScenario("double_hold_same_key_is_idempotent", [
            _hold(2, "order-0002"),
            _hold(2, "order-0002", check=lambda out: out["replayed"] is True),
            EvalStep("check_availability", {"event_id": "evt_dxb_concert", "tier": "vip"},
                     check=lambda out: out["tiers"][0]["available"] == 2),
        ]),
        EvalScenario("idempotency_key_reuse_with_new_quantity_conflicts", [
            _hold(1, "order-0003"),
            _hold(2, "order-0003", expect_error="IDEMPOTENCY_CONFLICT"),
        ]),
        EvalScenario("oversell_is_rejected", [
            _hold(5, "order-0004", expect_error="INSUFFICIENT_INVENTORY"),
            _avail("evt_dxb_concert", "vip", 4),
        ]),
        EvalScenario("expired_hold_returns_inventory", [
            _hold(4, "order-0005", ttl=60),
            _avail("evt_dxb_concert", "vip", 0),
            EvalStep("check_availability", {"event_id": "evt_dxb_concert", "tier": "vip"}, advance_seconds=61,
                     check=lambda out: out["tiers"][0]["available"] == 4),
            EvalStep("release_hold", _hold_id(0), expect_error="HOLD_EXPIRED"),
            _hold(4, "order-0005", ttl=60, expect_error="HOLD_EXPIRED"),
        ]),
        EvalScenario("release_returns_inventory_and_is_idempotent", [
            _hold(4, "order-0006"),
            EvalStep("release_hold", _hold_id(0), check=lambda out: out["already_released"] is False),
            EvalStep("release_hold", _hold_id(0), check=lambda out: out["already_released"] is True),
            _avail("evt_dxb_concert", "vip", 4),
        ]),
        EvalScenario("bad_arguments_are_rejected_safely", [
            _hold(0, "order-0007", expect_error="INVALID_ARGUMENTS"),
            _hold(1, "short", expect_error="INVALID_ARGUMENTS"),
            EvalStep("search_events", {"city": "Dubai", "date_from": "2027-02-01", "date_to": "2027-01-01"},
                     expect_error="INVALID_ARGUMENTS"),
            EvalStep("search_events", {"city": "Dubai", "seats": 2}, expect_error="INVALID_ARGUMENTS"),
            EvalStep("check_availability", {"event_id": "evt_missing"}, expect_error="EVENT_NOT_FOUND"),
            EvalStep("check_availability", {"event_id": "evt_dxb_concert", "tier": "balcony"},
                     expect_error="TIER_NOT_FOUND"),
            EvalStep("release_hold", {"hold_id": "hold_unknown"}, expect_error="HOLD_NOT_FOUND"),
        ]),
        EvalScenario("hallucinated_tool_is_contained", [
            EvalStep("purchase_tickets", {"event_id": "evt_dxb_concert"}, expect_error="not registered"),
        ]),
    ]


if __name__ == "__main__":
    report = asyncio.run(run_ticketing_evals())
    print(report.summary())
    raise SystemExit(0 if report.pass_rate == 1.0 else 1)
