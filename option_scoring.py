"""Deterministic normalization and ranking for provider-returned travel options.

This module never invents missing values. Scoring uses only fields that can be
recognized in the provider response, and missing fields are excluded from the
weighted average.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any


def to_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", ""))
        if match:
            try:
                return float(match.group())
            except ValueError:
                return None
    return None


def parse_duration_minutes(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.lower().strip()
    hours = re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)", text)
    minutes = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes)", text)
    if hours or minutes:
        return (float(hours.group(1)) * 60 if hours else 0.0) + (
            float(minutes.group(1)) if minutes else 0.0
        )
    return to_number(text)


def parse_budget_amount(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).lower().replace(",", "").strip()
    match = re.search(r"(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|k)?\b", text)
    if not match:
        return to_number(text)
    amount = float(match.group(1))
    unit = match.group(2) or ""
    if unit in {"lakh", "lakhs", "lac", "lacs"}:
        amount *= 100_000
    elif unit == "k":
        amount *= 1_000
    return amount


def parse_currency_code(value: Any) -> str | None:
    """Only accept explicit identifiers/symbols that are not ambiguous."""
    text = str(value or "").upper()
    aliases = (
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
    )
    for tokens, code in aliases:
        if any(token in text for token in tokens):
            return code
    return None


def _plain_data(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    if isinstance(value, list):
        result = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                result.append(_plain_data(item["text"]))
            else:
                result.append(_plain_data(item))
        return result
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            for i, char in enumerate(text):
                if char in "{[":
                    try:
                        parsed, _ = decoder.raw_decode(text[i:])
                        return parsed
                    except json.JSONDecodeError:
                        continue
            return value
    if isinstance(value, dict):
        return {k: _plain_data(v) for k, v in value.items()}
    return value


def _first(data: dict, paths: tuple[str, ...], default=None):
    for path in paths:
        current: Any = data
        for part in path.split("."):
            if isinstance(current, dict):
                current = current.get(part)
            elif isinstance(current, list) and part.isdigit():
                idx = int(part)
                current = current[idx] if idx < len(current) else None
            else:
                current = None
            if current is None:
                break
        if current not in (None, ""):
            return current
    return default


def _flight_records(payload: Any) -> list[dict]:
    data = _plain_data(payload)
    if isinstance(data, list):
        return [record for item in data for record in _flight_records(item)]
    if not isinstance(data, dict):
        return []

    for key in ("best_flights", "other_flights", "flights", "itineraries", "results"):
        value = data.get(key)
        if isinstance(value, list):
            records = []
            for item in value:
                if isinstance(item, dict) and isinstance(item.get("flights"), list):
                    records.append(item)
                else:
                    records.extend(_flight_records(item))
            if records:
                return records

    for key in ("data", "result", "json", "content"):
        value = data.get(key)
        if isinstance(value, (dict, list)):
            records = _flight_records(value)
            if records:
                return records

    if any(key in data for key in ("price", "total_price", "departure", "departure_time", "airline", "airlines")):
        return [data]
    return []


def normalize_flight_options(payloads: list[Any], search_mode: str) -> list[dict]:
    options: list[dict] = []
    for payload_index, item in enumerate(payloads, start=1):
        direction = None
        context_origin = None
        context_destination = None
        if isinstance(item, dict) and "__payload__" in item:
            direction = item.get("__direction__")
            context_origin = item.get("__origin__")
            context_destination = item.get("__destination__")
            item = item["__payload__"]
        for record_index, record in enumerate(_flight_records(item), start=1):
            legs = record.get("flights") if isinstance(record.get("flights"), list) else []
            first_leg = legs[0] if legs else {}
            last_leg = legs[-1] if legs else {}
            airlines = []
            for leg in legs:
                name = _first(leg, ("airline", "airline_name", "carrier"))
                if name and str(name) not in airlines:
                    airlines.append(str(name))
            # Some MCP tools return a flattened summary with `airlines` (plural),
            # while Google Flights-style records often expose `airline` per leg.
            top_airline = _first(record, ("airline", "airlines", "airline_name", "carrier"))
            if isinstance(top_airline, (list, tuple)):
                top_names = [str(name) for name in top_airline if name]
            elif top_airline:
                top_names = [name.strip() for name in str(top_airline).split(",") if name.strip()]
            else:
                top_names = []
            for name in reversed(top_names):
                if name not in airlines:
                    airlines.insert(0, name)

            raw_price = _first(record, ("price.amount", "price.value", "price", "total_price", "fare", "amount"))
            if isinstance(raw_price, dict):
                raw_price = _first(raw_price, ("amount", "value", "extracted", "lowest"))
            raw_stops = _first(record, ("stops", "number_of_stops"))
            if raw_stops is None and isinstance(record.get("layovers"), list):
                raw_stops = len(record["layovers"])
            elif raw_stops is None and direction in ("outbound", "return") and legs:
                raw_stops = max(0, len(legs) - 1)

            currency = _first(record, ("currency", "price.currency", "price.currency_code"))
            options.append({
                "id": f"flight-{payload_index}-{record_index}",
                "direction": direction or ("round_trip" if search_mode == "round_trip" else "one_way"),
                "search_mode": search_mode,
                "airline": ", ".join(airlines) or None,
                "departure": _first(record, ("departure", "departure_time", "departureDateTime"),
                                     _first(first_leg, ("departure_airport.time", "departure", "departure_time"))),
                "arrival": _first(record, ("arrival", "arrival_time", "arrivalDateTime"),
                                  _first(last_leg, ("arrival_airport.time", "arrival", "arrival_time"))),
                "duration": parse_duration_minutes(_first(record, ("total_duration", "duration", "duration_minutes"),
                                                            _first(first_leg, ("duration", "duration_minutes")))),
                "stops": to_number(raw_stops),
                "price": to_number(raw_price),
                "currency": currency.upper() if isinstance(currency, str) else currency,
                "origin": _first(record, ("origin", "departure_airport.id"), _first(first_leg, ("departure_airport.id",), context_origin)),
                "destination": _first(record, ("destination", "arrival_airport.id"), _first(last_leg, ("arrival_airport.id",), context_destination)),
                "flight_numbers": [str(n) for leg in legs if (n := _first(leg, ("flight_number", "flightNumber")))],
                "booking_link": _first(record, ("booking_link", "link", "url")),
                "booking_token": _first(record, ("booking_token", "departure_token")),
                "selectable": bool(airlines or raw_price is not None or _first(record, ("departure", "departure_time"), _first(first_leg, ("departure_airport.time",)))),
                "raw": record,
            })
    return options


def _relative_lower(value: float | None, values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if value is None or not valid:
        return None
    low, high = min(valid), max(valid)
    return 100.0 if math.isclose(low, high) else max(0.0, min(100.0, (high - value) / (high - low) * 100.0))


def _weighted_score(parts: dict[str, float | None], weights: dict[str, float]) -> float:
    available = [(key, score) for key, score in parts.items() if score is not None]
    weight_sum = sum(weights[key] for key, _ in available)
    if not weight_sum:
        return 0.0
    return round(sum(score * weights[key] for key, score in available) / weight_sum, 1)


def rank_flight_options(options: list[dict]) -> list[dict]:
    """Price 45%, journey time 30%, stops 25%; compare directions separately."""
    grouped: dict[str, list[dict]] = {}
    for option in options:
        grouped.setdefault(str(option.get("direction", "round_trip")), []).append(option)
    weights = {"price": 0.45, "duration": 0.30, "stops": 0.25}
    ranked = []
    for group in grouped.values():
        prices = [to_number(x.get("price")) for x in group]
        durations = [to_number(x.get("duration")) for x in group]
        stops = [to_number(x.get("stops")) for x in group]
        for index, option in enumerate(group):
            parts = {
                "price": _relative_lower(prices[index], prices),
                "duration": _relative_lower(durations[index], durations),
                "stops": _relative_lower(stops[index], stops),
            }
            option["score_breakdown"] = parts
            option["score"] = _weighted_score(parts, weights)
            ranked.append(option)
    return sorted(ranked, key=lambda x: x.get("score", 0), reverse=True)



def format_flight_options(options: list[dict], departure_date: str = "", return_date: str = "") -> str:
    """Render normalized options without using an LLM for simple formatting."""
    if not options:
        return "No structured flight candidates were available."

    groups = [
        (f"Round trip ({departure_date} to {return_date})", [x for x in options if x.get("direction") == "round_trip"]),
        (f"Outbound ({departure_date})", [x for x in options if x.get("direction") == "outbound"]),
        (f"Return ({return_date})", [x for x in options if x.get("direction") == "return"]),
    ]
    lines = ["## Available flight options"]
    for title, group in groups:
        if not group:
            continue
        lines.append(f"### {title}")
        for index, option in enumerate(group, start=1):
            price = option.get("price")
            currency = option.get("currency")
            price_text = (
                f"{currency} {price:,.0f}" if price is not None and currency
                else f"{price:,.0f} (currency not supplied)" if price is not None
                else "Not provided"
            )
            duration = option.get("duration")
            if duration is None:
                duration_text = "Not provided"
            else:
                hours, minutes = divmod(int(round(duration)), 60)
                duration_text = f"{hours}h {minutes}m" if hours else f"{minutes}m"
            stops = option.get("stops")
            stops_text = (
                "Not provided" if stops is None
                else "Non-stop" if stops == 0
                else f"{int(stops)} stop(s)"
            )
            lines.extend([
                f"**{index}. {option.get('airline') or 'Airline not provided'}**",
                f"- Departure: {option.get('departure') or 'Not provided'}",
                f"- Arrival: {option.get('arrival') or 'Not provided'}",
                f"- Duration: {duration_text}",
                f"- Stops: {stops_text}",
                f"- Price: {price_text}",
                f"- Recommendation score: {option.get('score', 'Not available')}/100",
            ])
            if option.get("origin") and option.get("destination"):
                lines.append(f"- Route: {option['origin']} → {option['destination']}")
            if option.get("flight_numbers"):
                lines.append(f"- Flight number(s): {', '.join(option['flight_numbers'])}")
            if option.get("booking_link"):
                lines.append(f"- Link: {option['booking_link']}")
            lines.append("")

    if len(lines) == 1:
        lines.append("No recognized flight direction was present in the provider response.")
    return "\n".join(lines).strip()

def compact_hotel_options(properties: list[dict], limit: int = 8) -> list[dict]:
    hotels = []
    for index, hotel in enumerate(properties, start=1):
        total = hotel.get("totalRate") or {}
        nightly = hotel.get("ratePerNight") or {}
        amenities = hotel.get("amenities") or []
        if not isinstance(amenities, list):
            amenities = [amenities]
        amenity_names = [
            str(x.get("name") or x.get("title") or x) if isinstance(x, dict) else str(x)
            for x in amenities
        ]
        name = str(hotel.get("name") or "Unknown hotel")
        hotels.append({
            "id": f"hotel-{index}",
            "name": name,
            "description": str(hotel.get("description") or "")[:240],
            "rating": to_number(hotel.get("overallRating")),
            "reviews": to_number(hotel.get("reviews")),
            "hotel_class": hotel.get("hotelClass"),
            "total_price": to_number(total.get("extractedLowest")),
            "nightly_price": to_number(nightly.get("extractedLowest")),
            "currency": total.get("currencyCode") or nightly.get("currencyCode"),
            "amenities": amenity_names[:8],
            "location": hotel.get("neighborhood") or hotel.get("address") or hotel.get("location"),
            "link": hotel.get("link"),
            "raw": hotel,
        })
    unique = {}
    for hotel in hotels:
        unique.setdefault(re.sub(r"\s+", " ", hotel["name"].strip().lower()), hotel)
    return list(unique.values())[:limit]


def rank_hotel_options(options: list[dict]) -> list[dict]:
    prices = [to_number(x.get("total_price")) for x in options]
    ratings = [to_number(x.get("rating")) for x in options]
    reviews = [to_number(x.get("reviews")) for x in options]
    weights = {"price": 0.45, "rating": 0.40, "reviews": 0.15}
    for i, option in enumerate(options):
        review_score = None if reviews[i] is None else min(100.0, math.log10(max(1.0, reviews[i]) + 1) / 4.0 * 100.0)
        parts = {
            "price": _relative_lower(prices[i], prices),
            "rating": max(0.0, min(100.0, ratings[i] / 5.0 * 100.0)) if ratings[i] is not None else None,
            "reviews": review_score,
        }
        option["score_breakdown"] = parts
        option["score"] = _weighted_score(parts, weights)
    return sorted(options, key=lambda x: x.get("score", 0), reverse=True)


def pair_one_way_flights(outbound: list[dict], returning: list[dict]) -> list[dict]:
    """Pair only exact reverse airport routes with matching explicit currencies."""
    paired = []
    for out in outbound:
        for ret in returning:
            if not all((out.get("origin"), out.get("destination"), ret.get("origin"), ret.get("destination"))):
                continue
            if str(out["origin"]).upper() != str(ret["destination"]).upper():
                continue
            if str(out["destination"]).upper() != str(ret["origin"]).upper():
                continue
            out_price, ret_price = to_number(out.get("price")), to_number(ret.get("price"))
            out_currency = str(out.get("currency") or "").upper()
            ret_currency = str(ret.get("currency") or "").upper()
            if out_price is None or ret_price is None or not out_currency or out_currency != ret_currency:
                continue
            paired.append({
                "id": f"one-way-pair:{out.get('id')}:{ret.get('id')}",
                "direction": "combined_one_way",
                "outbound_flight_id": out.get("id"),
                "return_flight_id": ret.get("id"),
                "price": out_price + ret_price,
                "currency": out_currency,
                "score": ((to_number(out.get("score")) or 0.0) + (to_number(ret.get("score")) or 0.0)) / 2,
            })
    return paired


def budget_candidate_combinations(
    flights: list[dict], hotels: list[dict], budget: Any, flexibility: float = 0.15
) -> list[dict]:
    amount = parse_budget_amount(budget)
    budget_currency = parse_currency_code(budget)
    if amount is None or amount <= 0 or budget_currency is None:
        return []
    flexibility = max(0.10, min(0.20, float(flexibility)))
    cap = amount * (1.0 + flexibility)
    combinations = []
    for flight in flights:
        flight_price = to_number(flight.get("price"))
        flight_currency = str(flight.get("currency") or "").upper()
        if flight_price is None or not flight_currency or flight_currency != budget_currency:
            continue
        for hotel in hotels:
            hotel_price = to_number(hotel.get("total_price"))
            hotel_currency = str(hotel.get("currency") or "").upper()
            if hotel_price is None or hotel_currency != budget_currency:
                continue
            subtotal = flight_price + hotel_price
            if subtotal > cap:
                continue
            penalty = max(0.0, subtotal - amount) / amount * 100.0
            combinations.append({
                "flight_id": flight.get("id"),
                "outbound_flight_id": flight.get("outbound_flight_id"),
                "return_flight_id": flight.get("return_flight_id"),
                "hotel_id": hotel.get("id"),
                "flight_hotel_subtotal": subtotal,
                "currency": budget_currency,
                "budget_status": "within_budget" if subtotal <= amount else "within_flexibility",
                "combined_score": round(((to_number(flight.get("score")) or 0) + (to_number(hotel.get("score")) or 0)) / 2 - penalty, 1),
            })
    return sorted(combinations, key=lambda x: x["combined_score"], reverse=True)
