"""Event-ticketing MCP tool pack.

Four tools an agent can call through :class:`MCPToolRegistry`:

* ``search_events``      - find events by city, date window and category
* ``check_availability`` - remaining inventory per ticket tier
* ``hold_seats``         - reserve inventory for a short TTL, keyed by an idempotency key
* ``release_hold``       - return a held allocation to inventory

Every tool validates its arguments against a strict Pydantic model (unknown
fields rejected) whose JSON Schema is published as the tool's
``parameters_schema``. Domain failures raise :class:`TicketingError`, which the
registry turns into a ``success=False`` result carrying a stable error code and
no stack trace or echoed input.
"""

import threading
import uuid
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agentic_mcp.registry import MCPToolRegistry

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TicketingError(Exception):
    """Domain error with a stable, machine-readable code for agents to branch on."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


class EventCategory(str, Enum):
    CONCERT = "concert"
    SPORTS = "sports"
    COMEDY = "comedy"
    THEATRE = "theatre"
    ATTRACTION = "attraction"


class HoldStatus(str, Enum):
    ACTIVE = "ACTIVE"
    RELEASED = "RELEASED"
    EXPIRED = "EXPIRED"


class Tier(BaseModel):
    name: str
    price_minor: int = Field(..., ge=0, description="Price in minor currency units")
    currency: str = Field(..., min_length=3, max_length=3)
    capacity: int = Field(..., ge=0)


class Event(BaseModel):
    event_id: str
    name: str
    city: str
    category: EventCategory
    starts_at: datetime
    tiers: Dict[str, Tier]


class Hold(BaseModel):
    hold_id: str
    event_id: str
    tier: str
    quantity: int
    idempotency_key: str
    expires_at: datetime
    status: HoldStatus = HoldStatus.ACTIVE


# --- Tool argument schemas -------------------------------------------------

class _StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SearchEventsArgs(_StrictArgs):
    city: str = Field(..., min_length=2, max_length=64)
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    category: Optional[EventCategory] = None
    limit: int = Field(10, ge=1, le=50)

    @model_validator(mode="after")
    def _window_is_ordered(self) -> "SearchEventsArgs":
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be on or before date_to")
        return self


class CheckAvailabilityArgs(_StrictArgs):
    event_id: str = Field(..., min_length=1, max_length=64)
    tier: Optional[str] = Field(None, min_length=1, max_length=32)


class HoldSeatsArgs(_StrictArgs):
    event_id: str = Field(..., min_length=1, max_length=64)
    tier: str = Field(..., min_length=1, max_length=32)
    quantity: int = Field(..., ge=1, le=10)
    idempotency_key: str = Field(..., pattern=r"^[A-Za-z0-9_-]{8,64}$")
    ttl_seconds: int = Field(300, ge=30, le=900)


class ReleaseHoldArgs(_StrictArgs):
    hold_id: str = Field(..., min_length=1, max_length=64)


# --- In-memory store -------------------------------------------------------

class InMemoryTicketStore:
    """Thread-safe inventory with TTL holds. Expired holds are reclaimed lazily."""

    def __init__(self, events: List[Event], clock: Clock = utc_now):
        self._events = {e.event_id: e for e in events}
        self._clock = clock
        self._lock = threading.Lock()
        self._holds: Dict[str, Hold] = {}
        self._holds_by_key: Dict[str, str] = {}

    def _event(self, event_id: str) -> Event:
        event = self._events.get(event_id)
        if event is None:
            raise TicketingError("EVENT_NOT_FOUND", f"no event with id '{event_id}'")
        return event

    def _tier(self, event: Event, tier: str) -> Tier:
        if tier not in event.tiers:
            raise TicketingError(
                "TIER_NOT_FOUND",
                f"tier '{tier}' not offered for '{event.event_id}' (tiers: {sorted(event.tiers)})",
            )
        return event.tiers[tier]

    def _expire_due(self) -> None:
        now = self._clock()
        for hold in self._holds.values():
            if hold.status is HoldStatus.ACTIVE and hold.expires_at <= now:
                hold.status = HoldStatus.EXPIRED

    def _held(self, event_id: str, tier: str) -> int:
        return sum(
            h.quantity
            for h in self._holds.values()
            if h.status is HoldStatus.ACTIVE and h.event_id == event_id and h.tier == tier
        )

    def search(self, args: SearchEventsArgs) -> List[Dict[str, Any]]:
        city = args.city.casefold()
        matches = [
            e for e in self._events.values()
            if e.city.casefold() == city
            and (args.category is None or e.category == args.category)
            and (args.date_from is None or e.starts_at.date() >= args.date_from)
            and (args.date_to is None or e.starts_at.date() <= args.date_to)
        ]
        matches.sort(key=lambda e: (e.starts_at, e.event_id))
        return [
            {
                "event_id": e.event_id,
                "name": e.name,
                "city": e.city,
                "category": e.category.value,
                "starts_at": e.starts_at.isoformat(),
                "from_price_minor": min((t.price_minor for t in e.tiers.values()), default=None),
            }
            for e in matches[: args.limit]
        ]

    def availability(self, args: CheckAvailabilityArgs) -> Dict[str, Any]:
        with self._lock:
            self._expire_due()
            event = self._event(args.event_id)
            names = [args.tier] if args.tier else sorted(event.tiers)
            tiers = []
            for name in names:
                tier = self._tier(event, name)
                tiers.append({
                    "tier": name,
                    "available": tier.capacity - self._held(event.event_id, name),
                    "price_minor": tier.price_minor,
                    "currency": tier.currency,
                })
            return {"event_id": event.event_id, "tiers": tiers}

    def hold(self, args: HoldSeatsArgs) -> Dict[str, Any]:
        with self._lock:
            self._expire_due()
            existing_id = self._holds_by_key.get(args.idempotency_key)
            if existing_id is not None:
                return self._replay(self._holds[existing_id], args)

            event = self._event(args.event_id)
            tier = self._tier(event, args.tier)
            available = tier.capacity - self._held(event.event_id, args.tier)
            if args.quantity > available:
                raise TicketingError(
                    "INSUFFICIENT_INVENTORY",
                    f"requested {args.quantity} but only {available} left in '{args.tier}'",
                )
            hold = Hold(
                hold_id=f"hold_{uuid.uuid4().hex[:12]}",
                event_id=event.event_id,
                tier=args.tier,
                quantity=args.quantity,
                idempotency_key=args.idempotency_key,
                expires_at=self._clock() + timedelta(seconds=args.ttl_seconds),
            )
            self._holds[hold.hold_id] = hold
            self._holds_by_key[args.idempotency_key] = hold.hold_id
            return self._hold_view(hold, replayed=False)

    def _replay(self, hold: Hold, args: HoldSeatsArgs) -> Dict[str, Any]:
        if (hold.event_id, hold.tier, hold.quantity) != (args.event_id, args.tier, args.quantity):
            raise TicketingError(
                "IDEMPOTENCY_CONFLICT",
                "idempotency_key was already used with different event, tier or quantity",
            )
        if hold.status is not HoldStatus.ACTIVE:
            raise TicketingError(
                f"HOLD_{hold.status.value}",
                f"hold '{hold.hold_id}' for this key is {hold.status.value.lower()}; use a new idempotency_key",
            )
        return self._hold_view(hold, replayed=True)

    def release(self, args: ReleaseHoldArgs) -> Dict[str, Any]:
        with self._lock:
            self._expire_due()
            hold = self._holds.get(args.hold_id)
            if hold is None:
                raise TicketingError("HOLD_NOT_FOUND", f"no hold with id '{args.hold_id}'")
            if hold.status is HoldStatus.EXPIRED:
                raise TicketingError("HOLD_EXPIRED", f"hold '{hold.hold_id}' already expired; inventory was reclaimed")
            already = hold.status is HoldStatus.RELEASED
            hold.status = HoldStatus.RELEASED
            return {"hold_id": hold.hold_id, "status": hold.status.value, "already_released": already}

    @staticmethod
    def _hold_view(hold: Hold, replayed: bool) -> Dict[str, Any]:
        view = hold.model_dump(mode="json", exclude={"idempotency_key"})
        view["replayed"] = replayed
        return view


# --- Registry wiring -------------------------------------------------------

def _validated(model: Type[_StrictArgs], fn: Callable[[Any], Any]) -> Callable[..., Any]:
    def handler(**kwargs: Any) -> Any:
        try:
            args = model.model_validate(kwargs)
        except ValidationError as exc:
            # Report field paths and reasons only; never echo raw input back to the agent.
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
                for err in exc.errors()
            )
            raise TicketingError("INVALID_ARGUMENTS", problems) from None
        return fn(args)

    return handler


def register_ticketing_tools(registry: MCPToolRegistry, store: InMemoryTicketStore) -> None:
    specs = [
        ("search_events", "Search upcoming events by city, optional date window and category.",
         SearchEventsArgs, store.search),
        ("check_availability", "Return remaining tickets and price per tier for an event.",
         CheckAvailabilityArgs, store.availability),
        ("hold_seats", "Temporarily hold tickets in a tier. Retries with the same idempotency_key "
         "return the original hold instead of holding twice.", HoldSeatsArgs, store.hold),
        ("release_hold", "Release an active hold and return its tickets to inventory.",
         ReleaseHoldArgs, store.release),
    ]
    for name, description, model, fn in specs:
        registry.register_tool(
            name=name,
            description=description,
            parameters_schema=model.model_json_schema(),
            handler=_validated(model, fn),
        )


def demo_catalog() -> List[Event]:
    """Small seeded catalog used by the eval suite and tests."""

    def at(day: int, hour: int) -> datetime:
        return datetime(2027, 1, day, hour, tzinfo=timezone.utc)

    return [
        Event(event_id="evt_dxb_concert", name="Desert Lights Live", city="Dubai",
              category=EventCategory.CONCERT, starts_at=at(15, 16),
              tiers={"general": Tier(name="general", price_minor=25000, currency="AED", capacity=100),
                     "vip": Tier(name="vip", price_minor=95000, currency="AED", capacity=4)}),
        Event(event_id="evt_dxb_comedy", name="Late Night Stand-up", city="Dubai",
              category=EventCategory.COMEDY, starts_at=at(20, 18),
              tiers={"general": Tier(name="general", price_minor=15000, currency="AED", capacity=50)}),
        Event(event_id="evt_auh_sports", name="Capital Derby", city="Abu Dhabi",
              category=EventCategory.SPORTS, starts_at=at(18, 15),
              tiers={"stand": Tier(name="stand", price_minor=8000, currency="AED", capacity=200)}),
        Event(event_id="evt_ruh_theatre", name="Riyadh Season Gala", city="Riyadh",
              category=EventCategory.THEATRE, starts_at=at(25, 17),
              tiers={"orchestra": Tier(name="orchestra", price_minor=30000, currency="SAR", capacity=30)}),
    ]
