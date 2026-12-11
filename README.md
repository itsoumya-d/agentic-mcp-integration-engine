# Agentic MCP Integration Engine

Deterministic, production-ready runtime for Agentic AI orchestration, external systems integration, and Model Context Protocol (MCP) tool execution.

## Core Capabilities
- **Model Context Protocol (MCP) Registry**: Discovers and invokes structured tools with input schema validation and error isolation.
- **Agentic Trajectory Orchestrator**: Multi-step planning, automated tool dispatch, intermediate verification, and failure recovery.
- **FastAPI Webhook & Integration Ingestion**: Asynchronous event-driven triggers with execution tracking and structured logging.
- **Zero Gimmicks**: Strict type safety with Pydantic v2 and async-first execution.

## Event-Ticketing MCP Tool Pack + Evals
`agentic_mcp.ticketing` registers four tools on an `MCPToolRegistry`, backed by a thread-safe in-memory store:

| Tool | What it does |
| --- | --- |
| `search_events` | Events by city (case-insensitive), optional `date_from`/`date_to` window and category |
| `check_availability` | Remaining tickets and price per tier |
| `hold_seats` | Holds tickets for `ttl_seconds` (30-900). Retrying with the same `idempotency_key` returns the original hold; reusing it with different arguments fails with `IDEMPOTENCY_CONFLICT` |
| `release_hold` | Returns a hold's tickets to inventory (safe to repeat) |

Arguments are validated by strict Pydantic models (unknown fields rejected) whose JSON Schema is published as each tool's `parameters_schema`. Failures come back as `success=False` results with a stable code (`INVALID_ARGUMENTS`, `EVENT_NOT_FOUND`, `TIER_NOT_FOUND`, `INSUFFICIENT_INVENTORY`, `HOLD_NOT_FOUND`, `HOLD_EXPIRED`, `IDEMPOTENCY_CONFLICT`) and never echo raw input. Expired holds are reclaimed automatically.

```python
from agentic_mcp.registry import MCPToolRegistry
from agentic_mcp.ticketing import InMemoryTicketStore, demo_catalog, register_ticketing_tools

registry = MCPToolRegistry()
register_ticketing_tools(registry, InMemoryTicketStore(demo_catalog()))
```

`agentic_mcp.ticketing_evals` replays agent-style tool-call trajectories (valid searches, bad arguments, double holds, oversell, expired holds, hallucinated tools) against a fresh store with a fake clock, and reports a pass rate. No network is used.

```bash
python -m agentic_mcp.ticketing_evals   # prints each scenario and "pass rate: 11/11 (100%)"; exits 1 on any failure
```

## Testing & CI
```bash
pip install -e ".[dev]"
pytest -v
```
