"""Room availability and stay options for a party (FR-11); no guest identity is required."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from hotel_assistant.core.tool_registry import ToolExecutionError
from hotel_assistant.reservations.cloudbeds import CloudbedsClient

MAX_NIGHTS = 30
MAX_GUESTS_PER_SEARCH = 20
# Cloudbeds may omit maxGuests; the hotel's rooms are doubles.
DEFAULT_ROOM_CAPACITY = 2
DEFAULT_ADULTS = 2
# Every option lists up to 4 rates; more options do not fit a WhatsApp message (1600 chars).
MAX_OPTIONS = 4
# Rate-name tags from the official hotel document ("Rates, inclusions and cancellation
# policies"). Keep them in sync with the document if the hotel changes its rate naming.
NO_BREAKFAST_TAGS = ("room only", "without breakfast")
NON_REFUNDABLE_TAG = "non refundable"
# Cloudbeds returns no minimum-stay data: an empty result for a short stay may be a minimum
# stay restriction, so longer stays from the same arrival are probed up to this length.
MIN_STAY_PROBE_NIGHTS = 7
# Free cancellation window of the flexible rate (official hotel document): with fewer days
# left before arrival, only non-refundable rates are offered.
FLEXIBLE_MIN_DAYS_BEFORE_ARRIVAL = 14

Cancellation = Literal["flexible", "non-refundable"]
RateKind = tuple[bool, Cancellation]
# The hotel's base rate (Cloudbeds rateBasis "base_rate", named "default") is the flexible
# rate with breakfast included, as stated in the official hotel document.
BASE_RATE_KIND: RateKind = (True, "flexible")


@dataclass(frozen=True)
class ExtraBedPricing:
    """Per-night supplement for one extra bed (one more guest than the room's capacity)."""

    adult_per_night: float
    child_per_night: float


class AvailabilityArgs(BaseModel):
    check_in: date | None = Field(
        default=None,
        description="Arrival date in YYYY-MM-DD format; leave out if the guest gave no dates.",
    )
    check_out: date | None = Field(
        default=None,
        description="Departure date in YYYY-MM-DD format; leave out if the guest gave none.",
    )
    adults: int | None = Field(
        default=None,
        ge=1,
        le=MAX_GUESTS_PER_SEARCH,
        description="Number of adults the guest gave; leave out if not given.",
    )
    children: int = Field(default=0, ge=0, le=MAX_GUESTS_PER_SEARCH, description="Number of children.")


@dataclass
class _RoomType:
    name: str
    capacity: int
    available: int
    # Stay price of the cheapest rate of each kind (breakfast included, cancellation).
    rates: dict[RateKind, float | None] = field(default_factory=dict)

    @property
    def reference_price(self) -> float:
        prices = [price for price in self.rates.values() if price is not None]
        return min(prices) if prices else math.inf


def rate_kind(rate_name: str) -> RateKind:
    """Apply the official document's rate-name tags: meal inclusion and cancellation policy."""
    normalized = " ".join(re.sub(r"[-_/]", " ", rate_name.casefold()).split())
    if normalized == "default":
        return BASE_RATE_KIND
    breakfast = not any(tag in normalized for tag in NO_BREAKFAST_TAGS)
    cancellation: Cancellation = (
        "non-refundable" if NON_REFUNDABLE_TAG in normalized else "flexible"
    )
    return breakfast, cancellation


def check_room_availability(
    cloudbeds: CloudbedsClient,
    args: AvailabilityArgs,
    *,
    extra_beds: ExtraBedPricing | None = None,
    booking_url: str | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Validate the stay, query Cloudbeds, and return priced stay options for the party."""
    current = today or date.today()
    adults = args.adults or DEFAULT_ADULTS
    dates_assumed = args.check_in is None and args.check_out is None
    # No dates means tonight; a missing departure means one night.
    check_in = args.check_in or (
        args.check_out - timedelta(days=1) if args.check_out else current
    )
    check_out = args.check_out or check_in + timedelta(days=1)
    if check_in < current:
        raise ToolExecutionError("The arrival date is in the past.")
    nights = (check_out - check_in).days
    if nights < 1:
        raise ToolExecutionError("The departure date must be after the arrival date.")
    if nights > MAX_NIGHTS:
        raise ToolExecutionError(f"Stays longer than {MAX_NIGHTS} nights need the front desk.")
    # Flexible rates are only free to cancel up to 14 days before arrival; closer arrivals
    # are offered non-refundable rates only.
    flexible_offered = (check_in - current).days >= FLEXIBLE_MIN_DAYS_BEFORE_ARRIVAL

    def search(stay_end: date) -> tuple[str | None, list[dict[str, Any]]]:
        # A room costs the same for 1 or 2 guests: price one room at standard occupancy and
        # split larger parties with the stay options.
        query_adults = min(adults, DEFAULT_ROOM_CAPACITY)
        query_children = min(args.children, DEFAULT_ROOM_CAPACITY - query_adults)
        records = cloudbeds.get_available_room_types(
            check_in, stay_end, adults=query_adults, children=query_children, rooms=1
        )
        stay_nights = (stay_end - check_in).days
        found_currency, room_types = _room_types(records, stay_nights)
        if not flexible_offered:
            for room_type in room_types:
                room_type.rates = {
                    kind: price
                    for kind, price in room_type.rates.items()
                    if kind[1] != "flexible"
                }
        return found_currency, _stay_options(
            room_types, adults, args.children, stay_nights, extra_beds
        )

    currency, options = search(check_out)
    minimum_stay: dict[str, Any] | None = None
    if not options and nights < MIN_STAY_PROBE_NIGHTS:
        minimum_stay = _probe_minimum_stay(search, check_in, nights)
        if minimum_stay is not None:
            currency = currency or minimum_stay.get("currency")
    result: dict[str, Any] = {
        "check_in": check_in.isoformat(),
        "check_out": check_out.isoformat(),
        "nights": nights,
        "adults": adults,
        "children": args.children,
        "currency": currency,
        "available": bool(options),
        "options": options,
    }
    if booking_url:
        # The assistant cannot create reservations; guests book on the hotel's booking engine.
        result["booking_url"] = booking_url
    assumptions = []
    if dates_assumed:
        assumptions.append("no dates were given, so this is for tonight (one night)")
    elif args.check_out is None:
        assumptions.append("no departure date was given, so this is for one night")
    if args.adults is None:
        assumptions.append("no number of guests was given, so this is for 2 adults")
    if assumptions:
        result["assumed"] = "; ".join(assumptions)
    if not flexible_offered:
        result["rates_note"] = (
            f"Arrival is less than {FLEXIBLE_MIN_DAYS_BEFORE_ARRIVAL} days away, so only "
            "non-refundable rates are offered."
        )
    instructions: list[str] = []
    shown_options = options
    if minimum_stay is not None:
        minimum_stay.pop("currency", None)
        result["minimum_stay"] = minimum_stay
        shown_options = minimum_stay["options"]
        instructions.append(
            f"Nothing can be booked for {nights} night(s) from this arrival because of a "
            f"minimum stay of {minimum_stay['nights']} nights. Tell the guest and present the "
            f"minimum_stay options: a {minimum_stay['nights']}-night stay arriving on "
            f"{check_in.isoformat()} and leaving on {minimum_stay['check_out']}."
        )
    elif len({option["strategy"] for option in options}) > 1:
        instructions.append(
            "Present every option with its rates and total prices and ask the guest which one "
            "they prefer."
        )
    for option in shown_options:
        option["label"] = _option_label(option, currency, extra_beds)
    if shown_options:
        # Rendered in code so every price keeps its currency and the list stays short.
        result["options_text"] = _options_text(shown_options, currency)
        instructions.append(
            "Include options_text exactly as given (it already lists every option with its "
            "prices); do not rewrite or recalculate the prices. Keep the rest of the answer "
            "short, with no bold text."
        )
    if any(option.get("extra_beds") for option in shown_options):
        instructions.append(
            "Say that the prices of options with an extra bed already include the extra-bed "
            "supplement."
        )
    if not flexible_offered and shown_options:
        instructions.append("Tell the guest that only non-refundable rates are offered (rates_note).")
    if booking_url and shown_options:
        instructions.append(f"End by telling the guest to book at {booking_url}.")
    if instructions:
        result["instruction"] = " ".join(instructions)
    return result


def format_price(amount: float | None, currency: str | None) -> str:
    """Guest-facing price, e.g. "€116.80"; the euro sign is used for EUR."""
    if amount is None:
        return "price on request"
    if currency in (None, "EUR"):
        return f"€{amount:.2f}"
    return f"{amount:.2f} {currency}"


def _options_text(options: list[dict[str, Any]], currency: str | None) -> str:
    """WhatsApp-ready list of the options: a heading per option and one line per rate."""
    blocks = []
    for option in options:
        lines = [f"{option['label']}:"]
        for rate in option["rates"]:
            meal = "Breakfast included" if rate["breakfast_included"] else "Room only"
            lines.append(
                f"- {meal}, {rate['cancellation']}: "
                f"{format_price(rate['total_price'], currency)}"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _option_label(
    option: dict[str, Any], currency: str | None, pricing: ExtraBedPricing | None
) -> str:
    """Guest-facing heading of an option, including the extra-bed supplement if any."""
    rooms = " + ".join(f"{room['count']} {room['room_type']}" for room in option["rooms"])
    beds = option.get("extra_beds")
    if not beds or pricing is None:
        return rooms
    parts = []
    if beds["adult"]:
        adult_price = format_price(pricing.adult_per_night, currency)
        parts.append(f"{beds['adult']} for an adult ({adult_price}/night)")
    if beds["child"]:
        child_price = format_price(pricing.child_per_night, currency)
        parts.append(f"{beds['child']} for a child ({child_price}/night)")
    return (
        f"{rooms} with extra bed: {' and '.join(parts)}; prices include the extra-bed "
        "supplement"
    )


def _probe_minimum_stay(
    search: Callable[[date], tuple[str | None, list[dict[str, Any]]]],
    check_in: date,
    nights: int,
) -> dict[str, Any] | None:
    """Find the shortest bookable stay from the same arrival, if a minimum stay blocks it.

    One probe at the longest length tells a sold-out period (one extra call) from a minimum
    stay; only then are the lengths in between tried, shortest first.
    """
    longest_end = check_in + timedelta(days=MIN_STAY_PROBE_NIGHTS)
    longest_currency, longest_options = search(longest_end)
    if not longest_options:
        return None
    for probe_nights in range(nights + 1, MIN_STAY_PROBE_NIGHTS):
        stay_end = check_in + timedelta(days=probe_nights)
        found_currency, found_options = search(stay_end)
        if found_options:
            return _minimum_stay(probe_nights, stay_end, found_currency, found_options)
    return _minimum_stay(MIN_STAY_PROBE_NIGHTS, longest_end, longest_currency, longest_options)


def _minimum_stay(
    nights: int, check_out: date, currency: str | None, options: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "nights": nights,
        "check_out": check_out.isoformat(),
        "currency": currency,
        "options": options,
    }


def _room_types(records: list[dict[str, Any]], nights: int) -> tuple[str | None, list[_RoomType]]:
    currency: str | None = None
    by_name: dict[str, _RoomType] = {}
    for record in records:
        currency = currency or _currency_code(record.get("propertyCurrency"))
        rooms = record.get("propertyRooms")
        if not isinstance(rooms, list):
            continue
        # Cloudbeds may list one entry per rate plan of the same room type.
        for room in rooms:
            if not isinstance(room, dict):
                continue
            available = _as_int(room.get("roomsAvailable"))
            if available is None or available < 1:
                continue
            name = str(room.get("roomTypeName") or "Room")
            room_type = by_name.setdefault(
                name,
                _RoomType(
                    name=name,
                    capacity=_as_int(room.get("maxGuests")) or DEFAULT_ROOM_CAPACITY,
                    available=available,
                ),
            )
            room_type.available = max(room_type.available, available)
            rate_name = str(room.get("ratePlanNamePublic") or room.get("ratePlanNamePrivate") or "")
            kind = (
                BASE_RATE_KIND
                if room.get("rateBasis") == "base_rate" or rate_name.strip().casefold() == "default"
                else rate_kind(rate_name)
            )
            price = _stay_price(room, nights)
            previous = room_type.rates.get(kind)
            if kind not in room_type.rates or (
                price is not None and (previous is None or price < previous)
            ):
                room_type.rates[kind] = price
    return currency, list(by_name.values())


def _stay_price(room: dict[str, Any], nights: int) -> float | None:
    nightly = _nightly_rates(room.get("roomRateDetailed"))
    if len(nightly) == nights:
        return round(sum(nightly.values()), 2)
    rate = room.get("roomRate")
    if isinstance(rate, (int, float)) and not isinstance(rate, bool):
        return float(rate)
    return None


def _stay_options(
    room_types: list[_RoomType],
    adults: int,
    children: int,
    nights: int,
    extra_beds: ExtraBedPricing | None,
) -> list[dict[str, Any]]:
    party = adults + children
    options: list[dict[str, Any]] = []
    # Extra beds are offered only to parties larger than a double room.
    strategies = (
        [False, True] if extra_beds is not None and party > DEFAULT_ROOM_CAPACITY else [False]
    )
    for with_extra_beds in strategies:
        per_type = [
            plan
            for room_type in room_types
            if (plan := _plan([room_type] * room_type.available, party, with_extra_beds))
        ]
        if not per_type:
            # No single room type has enough rooms free: combine the cheapest rooms.
            pool = [room_type for room_type in room_types for _ in range(room_type.available)]
            pool.sort(key=lambda room: room.reference_price)
            combined = _plan(pool, party, with_extra_beds)
            per_type = [combined] if combined else []
        for rooms in per_type:
            beds = max(0, party - sum(room.capacity for room in rooms))
            # Without a needed extra bed this plan is the same as separate rooms. With one,
            # these rooms cannot hold the party alone, so the extra beds save at least a room.
            if with_extra_beds and beds == 0:
                continue
            option = _describe(rooms, beds, children, nights, extra_beds if beds else None)
            if option["rates"]:
                options.append(option)
    options.sort(key=_cheapest_total)
    return options[:MAX_OPTIONS]


def _plan(pool: list[_RoomType], party: int, with_extra_beds: bool) -> list[_RoomType] | None:
    """Take rooms from the pool in order until the party fits; None if it never does."""
    chosen: list[_RoomType] = []
    capacity = 0
    for room in pool:
        if capacity >= party:
            break
        chosen.append(room)
        capacity += room.capacity + (1 if with_extra_beds else 0)
    return chosen if capacity >= party else None


def _describe(
    rooms: list[_RoomType],
    beds: int,
    children: int,
    nights: int,
    pricing: ExtraBedPricing | None,
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for room in rooms:
        counts[room.name] = counts.get(room.name, 0) + 1
    supplement = 0.0
    option: dict[str, Any] = {
        "strategy": (
            "rooms_with_extra_beds"
            if beds
            else ("single_room" if len(rooms) == 1 else "separate_rooms")
        ),
        "rooms": [{"room_type": name, "count": count} for name, count in counts.items()],
    }
    if beds and pricing is not None:
        # The extra bed goes to a child first, since it costs less.
        child_beds = min(children, beds)
        adult_beds = beds - child_beds
        supplement = round(
            nights * (adult_beds * pricing.adult_per_night + child_beds * pricing.child_per_night),
            2,
        )
        option["extra_beds"] = {"adult": adult_beds, "child": child_beds}
        option["extra_bed_supplement"] = supplement
    # A rate is offered for the option only when every room in it has that kind of rate.
    shared_kinds = set.intersection(*(set(room.rates) for room in rooms))
    rates = []
    for breakfast, cancellation in shared_kinds:
        prices = [room.rates[(breakfast, cancellation)] for room in rooms]
        room_price = (
            None
            if any(price is None for price in prices)
            else round(sum(price or 0 for price in prices), 2)
        )
        rate: dict[str, Any] = {"breakfast_included": breakfast, "cancellation": cancellation}
        if supplement:
            # Show the room price and the extra-bed supplement the total adds on top.
            rate["room_price"] = room_price
        rate["total_price"] = None if room_price is None else round(room_price + supplement, 2)
        rates.append(rate)
    rates.sort(key=lambda rate: (rate["total_price"] is None, rate["total_price"] or 0))
    option["rates"] = rates
    return option


def _cheapest_total(option: dict[str, Any]) -> float:
    totals = [rate["total_price"] for rate in option["rates"] if rate["total_price"] is not None]
    return min(totals) if totals else math.inf


def _currency_code(value: object) -> str | None:
    entries = value if isinstance(value, list) else [value]
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("currencyCode"), str):
            return str(entry["currencyCode"])
    return None


def _nightly_rates(value: object) -> dict[str, float]:
    rates: dict[str, float] = {}
    if not isinstance(value, list):
        return rates
    for entry in value:
        if not isinstance(entry, dict):
            continue
        night, rate = entry.get("date"), entry.get("rate")
        if isinstance(night, str) and isinstance(rate, (int, float)) and not isinstance(rate, bool):
            rates[night] = float(rate)
    return rates


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None
