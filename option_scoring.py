"""Deterministic scoring and normalization for fetched travel options.

The scoring layer does not infer personal preferences. On the first search it
uses only fields returned by the flight/hotel providers. Missing attributes are
excluded from the score and the remaining weights are re-normalized.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any


def as_plain_data(value: Any) -> Any:
    """Convert Pydantic/tool wrappers and MCP text content into Python data."""
    if hasattr(value, "model_dump"):
        value = value.model_dump()

    if isinstance(value, list):
        converted = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                converted.append(as_plain_data(item["text"]))
            else:
                converted.append(as_plain_data(item))
        return converted

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # MCP text may include a short prefix/suffix around its JSON object.
            decoder = json.JSONDecoder()
            for index, character in enumerate(text):
                if character not in "{[":
                    continue
                try:
                    parsed, _ = decoder.raw_decode(text[index:])
                    return parsed
                except json.JSONDecodeError:
                    continue
            return value

    if isinstance(value, dict):
        return {key: as_plain_data(item) for key, item in value.items()}

    return value


def _first(data: dict, paths: tuple[str, ...], default=None):
    for path in paths:
        current: Any = data
        for part in path.split("."):
            if isinstance(current, dict):
                current = current.get(part)
            elif isinstance(current, list) and part.isdigit():
                index = int(part)
                current = current[index] if index < len(current) else None
            else:
                current = None
            if current is None:
                break
        if current not in (None, ""):
            return current
    return default


def parse_duration_minutes(value: Any) -> float | None:
    """Parse provider durations such as 145 or '2 hr 25 min'."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        text = value.lower().strip()
        hours = re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)", text)
        minutes = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes)", text)
        if hours or minutes:
            return (
                (float(hours.group(1)) * 60 if hours else 0.0)
                + (float(minutes.group(1)) if minutes else 0.0)
            )
        return to_number(text)
    return None


def to_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.replace(",", "")
        match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
        if match:
            try:
                return float(match.group())
            except ValueError:
                return None
    return None


def parse_currency_code(value: Any) -> str | None:
    """Return an explicit ISO currency code; do not guess from an amount."""
    text = str(value or "").upper()
    aliases = [
        (("INR", "₹", "RS.", "RS "), "INR"),
        (("USD", "US$"), "USD"),
        (("EUR", "€"), "EUR"),
        (("GBP", "£"), "GBP"),
        (("AED",), "AED"),
        (("CAD",), "CAD"),
        (("AUD",), "AUD"),
        (("SGD",), "SGD"),
        (("JPY",), "JPY"),
        (("THB", "฿"), "THB"),
        (("MYR",), "MYR"),
        (("IDR",), "IDR"),
        (("LKR",), "LKR"),
    ]
    for tokens, code in aliases:
        if any(token in text for token in tokens):
            return code
    return None


def parse_budget(value: Any) -> float | None:
    """Parse common budget forms such as 'INR 80,000', '₹1.2 lakh'."""
    if value is None:
        return None
    text = str(value).lower().replace(",", "").strip()
    match = re.search(r"(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|k)?\b", text)
    if not match:
        return to_number(text)
    amount = float(match.group(1))
    unit = (match.group(2) or "").strip()
    if unit in {"lakh", "lakhs", "lac", "lacs"}:
        amount *= 100_000
    elif unit == "k":
        amount *= 1_000
    return amount


def _collect_flight_records(payload: Any) -> list[dict]:
    """Find candidate flight dictionaries in common Google Flights payloads."""
    data = as_plain_data(payload)
    if isinstance(data, list):
        records: list[dict] = []
        for item in data:
            records.extend(_collect_flight_records(item))
        return records

    if not isinstance(data, dict):
        return []

    for key in ("best_flights", "other_flights", "flights", "itineraries", "results"):
        value = data.get(key)
        if isinstance(value, list):
            found = []
            for item in value:
                if isinstance(item, dict):
                    # Serp-style result: an itinerary contains a flights list.
                    if isinstance(item.get("flights"), list):
                        found.append(item)
                    else:
                        found.extend(_collect_flight_records(item))
            if found:
                return found

    # Some wrappers put the actual payload under one of these properties.
    for key in ("data", "result", "json", "content"):
        value = data.get(key)
        if isinstance(value, (dict, list)):
            found = _collect_flight_records(value)
            if found:
                return found

    if any(key in data for key in ("price", "total_price", "departure", "airline")):
        return [data]

    return []


def normalize_flight_options(
    payloads: list[Any],
    search_mode: str,
) -> list[dict]:
    """Normalize round-trip or one-way flight search payloads."""
    options: list[dict] = []
    for payload_index, payload in enumerate(payloads, start=1):
        direction = None
        if isinstance(payload, dict) and "__payload__" in payload:
            direction = payload.get("__direction__")
            payload = payload["__payload__"]
        records = _collect_flight_records(payload)
        for record_index, record in enumerate(records, start=1):
            legs = record.get("flights") if isinstance(record.get("flights"), list) else []
            first_leg = legs[0] if legs else {}
            last_leg = legs[-1] if legs else {}

            airline_values = []
            for leg in legs:
                airline = _first(leg, ("airline", "airline_name", "carrier"))
                if airline and airline not in airline_values:
                    airline_values.append(str(airline))

            airline = _first(record, ("airline", "carrier", "name"))
            if airline:
                airline_values.insert(0, str(airline))

            departure = _first(
                record,
                ("departure", "departure_time", "departureDateTime"),
                default=_first(first_leg, ("departure_airport.time", "departure", "departure_time")),
            )
            arrival = _first(
                record,
                ("arrival", "arrival_time", "arrivalDateTime"),
                default=_first(last_leg, ("arrival_airport.time", "arrival", "arrival_time")),
            )
            duration = _first(
                record,
                ("total_duration", "duration", "duration_minutes"),
                default=_first(first_leg, ("duration", "duration_minutes")),
            )
            stops = _first(record, ("stops", "number_of_stops"))
            if stops is None:
                layovers = record.get("layovers")
                if isinstance(layovers, list):
                    stops = len(layovers)
                elif legs and direction in ("outbound", "return"):
                    stops = max(0, len(legs) - 1)
                # For a round-trip record, leg count may include both
                # outbound and return segments; do not infer stops from it.

            raw_price = _first(record, ("price.amount", "price.value", "price.extracted", "price", "total_price", "fare", "amount"))
            if isinstance(raw_price, dict):
                raw_price = _first(raw_price, ("amount", "value", "extracted", "lowest"))
            price = to_number(raw_price)
            option = {
                "id": f"flight-{payload_index}-{record_index}",
                "search_mode": search_mode,
                "direction": direction or ("round_trip" if search_mode == "round_trip" else "one_way"),
                "airline": ", ".join(airline_values) or (str(airline) if airline else None),
                "departure": departure,
                "arrival": arrival,
                "duration": parse_duration_minutes(duration) if duration is not None else None,
                "stops": to_number(stops),
                "price": price,
                "currency": _first(record, ("currency", "price.currency"), default=None),
                "flight_numbers": [
                    str(_first(leg, ("flight_number", "flightNumber")))
                    for leg in legs
                    if _first(leg, ("flight_number", "flightNumber"))
                ],
                "origin": _first(record, ("origin", "departure_airport.id"), default=_first(first_leg, ("departure_airport.id",))),
                "destination": _first(record, ("destination", "arrival_airport.id"), default=_first(last_leg, ("arrival_airport.id",))),
                "booking_link": _first(record, ("booking_link", "link", "url")),
                "booking_token": _first(record, ("booking_token", "departure_token")),
                "raw": record,
            }
            # Only candidates with at least some identity/price fields are selectable.
            option["selectable"] = bool(
                option["price"] is not None
                or option["airline"]
                or option["departure"]
            )
            options.append(option)
    return options


def _relative_lower(value: float | None, values: list[float | None]) -> float | None:
    usable = [item for item in values if item is not None]
    if value is None or not usable:
        return None
    low, high = min(usable), max(usable)
    if math.isclose(low, high):
        return 100.0
    return max(0.0, min(100.0, (high - value) / (high - low) * 100.0))


def _relative_higher(value: float | None, values: list[float | None]) -> float | None:
    usable = [item for item in values if item is not None]
    if value is None or not usable:
        return None
    low, high = min(usable), max(usable)
    if math.isclose(low, high):
        return 100.0
    return max(0.0, min(100.0, (value - low) / (high - low) * 100.0))


def _weighted_score(parts: dict[str, float | None], weights: dict[str, float]) -> float:
    available = [(key, score) for key, score in parts.items() if score is not None]
    weight_total = sum(weights[key] for key, _ in available)
    if not weight_total:
        return 0.0
    return round(sum(score * weights[key] for key, score in available) / weight_total, 1)


def rank_flight_options(options: list[dict]) -> list[dict]:
    """Initial neutral ranking: price 45%, duration 30%, stops 25%.

    No time-of-day or airline preference is assumed. If provider fields are
    missing, weights are re-normalized over the fields that do exist.
    """
    weights = {"price": 0.45, "duration": 0.30, "stops": 0.25}
    # Compare round-trip options with each other and outbound/return pools
    # independently. Prices from opposite directions should not compete.
    groups: dict[str, list[dict]] = {}
    for option in options:
        groups.setdefault(str(option.get("direction", "round_trip")), []).append(option)

    ranked = []
    for group in groups.values():
        prices = [to_number(option.get("price")) for option in group]
        durations = [to_number(option.get("duration")) for option in group]
        stops = [to_number(option.get("stops")) for option in group]
        for index, option in enumerate(group):
            breakdown = {
                "price": _relative_lower(prices[index], prices),
                "duration": _relative_lower(durations[index], durations),
                "stops": _relative_lower(stops[index], stops),
            }
            option["score_breakdown"] = breakdown
            option["score"] = _weighted_score(breakdown, weights)
            ranked.append(option)
    return sorted(ranked, key=lambda option: option.get("score", 0), reverse=True)


def format_flight_options(options: list[dict], departure_date: str = "", return_date: str = "") -> str:
    """Render structured flight candidates without spending an LLM call."""
    if not options:
        return "No structured flight candidates were available."

    round_trip = [item for item in options if item.get("direction") == "round_trip"]
    outbound = [item for item in options if item.get("direction") == "outbound"]
    returning = [item for item in options if item.get("direction") == "return"]

    def duration_text(value):
        if value is None:
            return "Not provided"
        minutes = int(round(float(value)))
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes}m" if hours else f"{minutes}m"

    def price_text(item):
        price = item.get("price")
        if price is None:
            return "Price not provided"
        currency = item.get("currency")
        return f"{currency} {price:,.0f}" if currency else f"{price:,.0f} (currency not supplied)"

    def add_group(title, group):
        lines = [f"### {title}"]
        for index, item in enumerate(group, start=1):
            stops = item.get("stops")
            stops_text = (
                "Stops not provided" if stops is None
                else "Non-stop" if stops == 0
                else f"{int(stops)} stop(s)"
            )
            lines.extend([
                f"**{index}. {item.get('airline') or 'Airline not provided'}**",
                f"- Departure: {item.get('departure') or 'Not provided'}",
                f"- Arrival: {item.get('arrival') or 'Not provided'}",
                f"- Duration: {duration_text(item.get('duration'))}",
                f"- Stops: {stops_text}",
                f"- Price: {price_text(item)}",
                f"- AI recommendation score: {item.get('score', 'Not available')}/100",
            ])
            if item.get("flight_numbers"):
                lines.append(f"- Flight number(s): {', '.join(item['flight_numbers'])}")
            if item.get("booking_link"):
                lines.append(f"- Link: {item['booking_link']}")
            lines.append("")
        return lines

    output = ["## Available flight options"]
    if round_trip:
        output.extend(add_group(
            f"Round trip ({departure_date} to {return_date})",
            round_trip,
        ))
    if outbound:
        output.extend(add_group(f"Outbound ({departure_date})", outbound))
    if returning:
        output.extend(add_group(f"Return ({return_date})", returning))
    if not round_trip and not outbound and not returning:
        output.extend(add_group("Available flights", options))
    return "\n".join(output).strip()


def compact_hotel_options(properties: list[dict], limit: int = 8) -> list[dict]:
    """Keep selection-relevant hotel fields without discarding unpriced hotels."""
    hotels = []
    for index, hotel in enumerate(properties, start=1):
        if not isinstance(hotel, dict):
            continue
        total_rate = hotel.get("totalRate") or {}
        nightly_rate = hotel.get("ratePerNight") or {}
        amenities = hotel.get("amenities") or []
        if not isinstance(amenities, list):
            amenities = [amenities]
        amenity_names = [
            str(item.get("name") or item.get("title") or item)
            if isinstance(item, dict) else str(item)
            for item in amenities
        ]
        hotel_name = str(hotel.get("name") or "Unknown hotel")
        description = str(hotel.get("description") or "")
        hotels.append({
            "id": f"hotel-{index}",
            "name": hotel_name,
            "description": description[:240],
            "rating": to_number(hotel.get("overallRating")),
            "reviews": to_number(hotel.get("reviews")),
            "hotel_class": hotel.get("hotelClass"),
            "total_price": to_number(total_rate.get("extractedLowest")),
            "nightly_price": to_number(nightly_rate.get("extractedLowest")),
            "currency": total_rate.get("currencyCode") or nightly_rate.get("currencyCode") or "INR",
            "amenities": amenity_names[:8],
            "location": hotel.get("neighborhood") or hotel.get("address") or hotel.get("location"),
            "distance_to_center": to_number(hotel.get("distanceToCenter") or hotel.get("distance_to_center")),
            "link": hotel.get("link"),
            "raw": hotel,
        })

    # De-duplicate by normalized name and preserve provider order otherwise.
    unique = {}
    for hotel in hotels:
        key = re.sub(r"\s+", " ", str(hotel["name"]).strip().lower())
        unique.setdefault(key, hotel)
    return list(unique.values())[:limit]


def rank_hotel_options(options: list[dict]) -> list[dict]:
    """Initial neutral hotel ranking using price, rating and review confidence."""
    prices = [to_number(option.get("total_price")) for option in options]
    ratings = [to_number(option.get("rating")) for option in options]
    reviews = [to_number(option.get("reviews")) for option in options]
    weights = {"price": 0.45, "rating": 0.40, "reviews": 0.15}

    for index, option in enumerate(options):
        rating = ratings[index]
        review_count = reviews[index]
        review_score = None
        if review_count is not None:
            # Log saturation: 10 reviews is useful; 10,000 is not 1,000x better.
            review_score = min(100.0, math.log10(max(1.0, review_count) + 1) / 4.0 * 100.0)
        breakdown = {
            "price": _relative_lower(prices[index], prices),
            "rating": max(0.0, min(100.0, rating / 5.0 * 100.0)) if rating is not None else None,
            "reviews": review_score,
        }
        option["score_breakdown"] = breakdown
        option["score"] = _weighted_score(breakdown, weights)
    return sorted(options, key=lambda option: option.get("score", 0), reverse=True)


def pair_one_way_flights(
    outbound_options: list[dict],
    return_options: list[dict],
) -> list[dict]:
    """Build round-trip-like candidates only for exact reverse airport routes."""
    paired = []
    for outbound in outbound_options:
        for returning in return_options:
            outbound_origin = outbound.get("origin")
            outbound_destination = outbound.get("destination")
            return_origin = returning.get("origin")
            return_destination = returning.get("destination")
            if not all((outbound_origin, outbound_destination, return_origin, return_destination)):
                continue
            if (
                str(outbound_origin).upper() != str(return_destination).upper()
                or str(outbound_destination).upper() != str(return_origin).upper()
            ):
                continue

            outbound_price = to_number(outbound.get("price"))
            return_price = to_number(returning.get("price"))
            outbound_currency = str(outbound.get("currency") or "").upper()
            return_currency = str(returning.get("currency") or "").upper()
            if (
                outbound_price is None
                or return_price is None
                or not outbound_currency
                or outbound_currency != return_currency
            ):
                continue

            paired.append({
                "id": f"one-way-pair:{outbound.get('id')}:{returning.get('id')}",
                "direction": "combined_one_way",
                "outbound_flight_id": outbound.get("id"),
                "return_flight_id": returning.get("id"),
                "price": outbound_price + return_price,
                "currency": outbound_currency,
                "score": (
                    (to_number(outbound.get("score")) or 0.0)
                    + (to_number(returning.get("score")) or 0.0)
                ) / 2.0,
                "outbound_option": outbound,
                "return_option": returning,
            })
    return paired


def budget_candidate_combinations(
    flight_options: list[dict],
    hotel_options: list[dict],
    budget: Any,
    flexibility: float = 0.15,
) -> list[dict]:
    """Rank candidate flight+hotel subtotals under budget plus 10-20% headroom.

    This is a subtotal check, not a claim that the full trip cost is known.
    """
    amount = parse_budget(budget)
    budget_currency = parse_currency_code(budget)
    if amount is None or amount <= 0 or budget_currency is None:
        return []
    flexibility = max(0.10, min(0.20, float(flexibility)))
    cap = amount * (1.0 + flexibility)
    combinations = []

    for flight in flight_options:
        flight_price = to_number(flight.get("price"))
        if flight_price is None:
            continue
        for hotel in hotel_options:
            hotel_price = to_number(hotel.get("total_price"))
            if hotel_price is None:
                continue
            flight_currency = str(flight.get("currency") or "").upper()
            hotel_currency = str(hotel.get("currency") or "").upper()
            # Never add values when the provider hasn't confirmed a shared currency.
            if (
                not flight_currency
                or flight_currency != hotel_currency
                or flight_currency != budget_currency
            ):
                continue
            subtotal = flight_price + hotel_price
            if subtotal > cap:
                continue
            flight_score = to_number(flight.get("score")) or 0.0
            hotel_score = to_number(hotel.get("score")) or 0.0
            excess_penalty = max(0.0, subtotal - amount) / amount * 100.0
            combinations.append({
                "flight_id": flight.get("id"),
                "outbound_flight_id": flight.get("outbound_flight_id"),
                "return_flight_id": flight.get("return_flight_id"),
                "hotel_id": hotel.get("id"),
                "flight_price": flight_price,
                "hotel_price": hotel_price,
                "flight_hotel_subtotal": subtotal,
                "within_stated_budget": subtotal <= amount,
                "budget_status": "within_budget" if subtotal <= amount else "within_flexibility",
                "combined_score": round((flight_score + hotel_score) / 2.0 - excess_penalty, 1),
            })

    return sorted(combinations, key=lambda item: item["combined_score"], reverse=True)
