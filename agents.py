import asyncio
import json
import re
from datetime import datetime, timedelta
from typing import Any, Literal
from langsmith import traceable
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt
from prompts import (get_prompt,flight,budget,itinerary,guardrail,supervisor,final_response_approved,final_response_rejected)
from mcp_client import (
    current_weather,
    forecast,
    search_google_hotels,
    search_one_way_flights,
    search_round_trip_flights,
    generate_google_flights_url,
)
from state import TravelState
from airport_resolver import resolve_airports
from config import get_llm, get_active_provider
from option_scoring import (
    normalize_flight_options,
    rank_flight_options,
    compact_hotel_options,
    rank_hotel_options,
    pair_one_way_flights,
    budget_candidate_combinations,
    format_flight_options,
)


def _format_weather_response(current_data, forecast_data):

    current_text = _tool_result_text(current_data)
    forecast_text = _tool_result_text(forecast_data)

    try:
        current = json.loads(current_text)
        forecast_payload = json.loads(forecast_text)
    except (json.JSONDecodeError, TypeError):
        return f"""### Current Weather
{current_text}

### Forecast
{forecast_text}
"""

    lines = [
        f"## Weather in {current.get('city', 'Unknown')}",
        "",
        "### Current Conditions",
        f"- Temperature: {current.get('temperature_c')}°C",
        f"- Feels like: {current.get('feels_like_c')}°C",
        f"- Condition: {current.get('condition')}",
        f"- Humidity: {current.get('humidity')}%",
        f"- Wind speed: {current.get('wind_speed')} m/s",
        "",
        "### Forecast",
    ]

    for item in forecast.get("forecast", []):
        lines.append(
            f"- {item['datetime']}: "
            f"{item['temperature']}°C, {item['weather']}"
        )

    return "\n".join(lines)

def _get_llm():
    return get_llm(get_active_provider())

# Structured outputs are used only where the graph needs machine-readable data.
# Normal specialist/final responses remain plain text.
class GuardrailOutput(BaseModel):
    allowed: bool = Field(description="Whether this is a travel-related request")
    reason: str = Field(default="", description="Short reason when the request is rejected")


class TripConstraints(BaseModel):
    destination: str = ""
    origin: str = ""
    duration: str = ""
    budget: str = ""
    departure_date: str = ""
    return_date: str = ""
    travel_style: str = ""
    destination_country: str = ""
    destination_airport_iata: str = ""
    special_preferences: list[str] = Field(default_factory=list)


class SupervisorOutput(BaseModel):
    request_type: Literal[
        "flight_only",
        "hotel_only",
        "weather_only",
        "budget_only",
        "itinerary_planning",
        "multi_service",
    ] = "itinerary_planning"
    selected_agents: list[str] = Field(default_factory=list)
    trip_constraints: TripConstraints = Field(default_factory=TripConstraints)
    reasoning: str = ""

def _get_weather_city(state: TravelState) -> str:
    constraints = state.get("trip_constraints") or {}

    city = (constraints.get("destination") or "").strip()

    if city:
        return city

    query = state.get("user_query", "")

    match = re.search(
        r"\b(?:in|at|for)\s+([A-Za-z][A-Za-z\s-]*?)(?:[?.!,]|$)",
        query,
        re.IGNORECASE,
    )

    if match:
        return match.group(1).strip()

    return ""

def _run_async(coro):
    """Run an async MCP call from a synchronous LangGraph node."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    import threading
    result = []
    error = []

    def runner():
        try:
            result.append(asyncio.run(coro))
        except Exception as exc:
            error.append(exc)

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()
    if error:
        raise error[0]
    return result[0] if result else None


def _safe_async(coro, default=""):
    try:
        return _run_async(coro)
    except Exception as exc:
        print(f"\n========== MCP ERROR ==========")
        print(type(exc).__name__)
        print(str(exc))
        print("===============================\n")
        return default

# ============================================================
# LLM HELPERS
# ============================================================

def _tool_result_text(result: Any) -> str:
    """Extract displayable text from a structured MCP ToolResult."""
    if result is None:
        return ""

    data = getattr(result, "data", result)

    # MCP content blocks, e.g. [{"type": "text", "text": "..."}]
    if isinstance(data, list):
        parts = []
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                parts.append(_content_to_text(item))
        return "\n\n".join(part for part in parts if part).strip()

    if isinstance(data, dict):
        if isinstance(data.get("text"), str):
            return data["text"].strip()
        return json.dumps(data, ensure_ascii=False, indent=2)

    return _content_to_text(data).strip()

def _content_to_text(content: Any) -> str:
    """Normalize LangChain content from Gemini, Groq, etc. to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if "content" in content:
            return _content_to_text(content["content"])
        return ""
    if isinstance(content, (list, tuple)):
        return "\n".join(x for x in (_content_to_text(item) for item in content) if x)
    return str(content)


def _llm_text(system: str, prompt: str) -> str:
    """Invoke any configured chat model and always return plain text."""
    try:
        response = _get_llm().invoke(
            [
                SystemMessage(content=system),
                HumanMessage(content=prompt),
            ]
        )
        text = _content_to_text(getattr(response, "content", response)).strip()
        if not text:
            raise ValueError("LLM returned an empty response.")
        return text
    except Exception as exc:
        raise RuntimeError(f"LLM invocation failed: {exc}") from exc


async def _llm_text_async(system: str, prompt: str) -> str:
    """Async version used by specialist agents that run in parallel."""
    try:
        response = await _get_llm().ainvoke(
            [
                SystemMessage(content=system),
                HumanMessage(content=prompt),
            ]
        )
        text = _content_to_text(getattr(response, "content", response)).strip()
        if not text:
            raise ValueError("LLM returned an empty response.")
        return text
    except Exception as exc:
        raise RuntimeError(f"LLM invocation failed: {exc}") from exc

@traceable(name="Structured LLM invocation", run_type="chain")
def _structured_invoke(model_class, system: str, prompt: str):
    """Use Groq-native JSON Schema, then JSON mode; avoid forced-tool text retries."""
    model = _get_llm()
    provider = (get_active_provider() or "").lower()
    methods = ["json_schema", "json_mode"] if provider == "groq" else ["function_calling", "json_mode"]
    errors = []

    for method in methods:
        try:
            structured_model = model.with_structured_output(
                model_class,
                method=method,
                strict=False,
                include_raw=True,
            )
            messages = [SystemMessage(content=system), HumanMessage(content=prompt)]
            if method == "json_mode":
                schema = json.dumps(model_class.model_json_schema(), ensure_ascii=False)
                messages[0] = SystemMessage(
                    content=(
                        system
                        + "\\nReturn exactly one JSON object matching this schema. "
                        + "Do not include Markdown or commentary.\\n"
                        + schema
                    )
                )
            result = structured_model.invoke(messages)

            if isinstance(result, model_class):
                return result
            if isinstance(result, dict):
                parsed = result.get("parsed")
                parsing_error = result.get("parsing_error")
                if parsed is not None and parsing_error is None:
                    return parsed
                raw = result.get("raw")
                raw_text = _content_to_text(getattr(raw, "content", raw)).strip()
                if raw_text:
                    try:
                        return _json_fallback(raw_text, model_class)
                    except Exception as exc:
                        errors.append(f"{method} parse: {exc}")
                if parsing_error:
                    errors.append(f"{method}: {parsing_error}")
        except Exception as exc:
            errors.append(f"{method}: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        f"Structured output failed for {model_class.__name__}: " + " | ".join(errors)
    )


def _json_fallback(text: str, model_class):
    """Last-resort parser for providers/models without structured-output support."""
    text = _content_to_text(text).strip()
    if not text:
        raise ValueError("LLM returned an empty response.")

    cleaned = (
        text.replace("```json", "")
        .replace("```JSON", "")
        .replace("```", "")
        .strip()
    )

    # First attempt: direct JSON parsing
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        data = None

        # Second attempt: extract a JSON object from surrounding text
        for index, character in enumerate(cleaned):
            if character != "{":
                continue

            try:
                data, _ = decoder.raw_decode(cleaned[index:])
                break
            except json.JSONDecodeError:
                continue

        if data is None:
            raise ValueError(
                f"Could not parse JSON from LLM response:\n{text}"
            )

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from the LLM.")

    return model_class.model_validate(data)

def normalize_trip_dates(constraints: dict) -> dict:
    """Derive a return date before specialist agents run."""

    departure = constraints.get("departure_date", "")
    return_date = constraints.get("return_date", "")
    duration = str(constraints.get("duration", ""))

    if departure and not return_date:
        match = re.search(r"(\d+)\s*(?:-\s*)?(?:day|days|night|nights)\b", duration.lower())
        if match:
            try:
                start = datetime.strptime(departure, "%Y-%m-%d")
                constraints["return_date"] = (start + timedelta(days=int(match.group(1)))).strftime("%Y-%m-%d")
            except ValueError:
                print("Could not derive return date.")

    return constraints

def _extract_trip_constraints(query: str) -> dict:
    """Conservatively extract common trip constraints from the user's wording."""
    text = query.strip()
    q = text.lower()
    result = {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "departure_date": "",
        "return_date": "",
        "travel_style": "",
        "destination_country": "",
        "destination_airport_iata": "",
        "special_preferences": [],
    }

    # Support both "from Delhi to Phuket" and "to Phuket from Delhi".
    route_patterns = (
        r"\bfrom\s+(?P<origin>[A-Za-z][A-Za-z .'-]*?)\s+to\s+(?P<destination>[A-Za-z][A-Za-z .'-]*?)(?=\s+(?:from|starting|departing|on|for|under|with|within|and)\b|[,?.!]|$)",
        r"\bto\s+(?P<destination>[A-Za-z][A-Za-z .'-]*?)\s+from\s+(?P<origin>[A-Za-z][A-Za-z .'-]*?)(?=\s+(?:from|starting|departing|on|for|under|with|within|and)\b|[,?.!]|$)",
    )
    for pattern in route_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            result["origin"] = match.group("origin").strip(" ,.")
            result["destination"] = match.group("destination").strip(" ,.")
            break

    # Duration: "3 day trip", "5 days", "4 nights".
    duration_match = re.search(r"\b(\d+)\s*(days?|nights?)\b", q)
    if duration_match:
        result["duration"] = f"{duration_match.group(1)} {duration_match.group(2).lower()}"

    # Date formats: ISO, "12 December 2026", "12 Dec 2026".
    date_patterns = (
        (r"\b(20\d{2}-\d{2}-\d{2})\b", "%Y-%m-%d"),
        (r"\b(\d{1,2}\s+[A-Za-z]+\s+20\d{2})\b", None),
        (r"\b([A-Za-z]+\s+\d{1,2},?\s+20\d{2})\b", None),
    )
    found_date = None
    for pattern, fmt in date_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            raw_date = match.group(1).replace(",", "")
            try:
                found_date = datetime.strptime(raw_date, fmt) if fmt else None
                if found_date is None:
                    for candidate_fmt in ("%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
                        try:
                            found_date = datetime.strptime(raw_date, candidate_fmt)
                            break
                        except ValueError:
                            continue
                if found_date:
                    break
            except ValueError:
                continue
    if found_date:
        result["departure_date"] = found_date.strftime("%Y-%m-%d")

    # Currency-aware budget extraction; preserve the user's original amount.
    budget_match = re.search(
        r"(?:under|within|budget(?:\s+of)?|below|less than)\s*"
        r"((?:₹|rs\.?\s*|inr\s*)?[\d,]+(?:\.\d+)?\s*(?:lakh|lakhs|k|million)?)",
        text,
        re.IGNORECASE,
    )
    if budget_match:
        amount = budget_match.group(1).strip()
        if re.search(r"\binr\b|₹|\brs\b", amount, re.IGNORECASE):
            result["budget"] = amount
        else:
            result["budget"] = f"INR {amount}"

    # Small grounded destination lookup for common destinations.
    destination_key = result["destination"].lower()
    destination_metadata = {
        "phuket": ("Thailand", "HKT"),
        "bangkok": ("Thailand", "BKK"),
        "singapore": ("Singapore", "SIN"),
        "dubai": ("United Arab Emirates", "DXB"),
        "bali": ("Indonesia", "DPS"),
        "kuala lumpur": ("Malaysia", "KUL"),
        "tokyo": ("Japan", "HND"),
        "paris": ("France", "CDG"),
        "london": ("United Kingdom", "LHR"),
    }
    if destination_key in destination_metadata:
        result["destination_country"], result["destination_airport_iata"] = destination_metadata[destination_key]

    if result["departure_date"] and result["duration"]:
        duration_days = re.search(r"(\d+)", result["duration"])
        if duration_days:
            try:
                start_date = datetime.strptime(result["departure_date"], "%Y-%m-%d")
                result["return_date"] = (
                    start_date + timedelta(days=int(duration_days.group(1)))
                ).strftime("%Y-%m-%d")
            except ValueError:
                pass

    return result


def _fallback_supervisor(query: str) -> dict:
    q = query.lower()
    flight_requested = any(word in q for word in ("flight", "flights", "fly", "flying", "airfare", "airline", "airport", "nonstop", "non-stop", "direct flight"))
    hotel_requested = any(word in q for word in ("hotel", "hotels", "stay", "accommodation", "resort", "where to stay"))
    weather_requested = any(word in q for word in ("weather", "forecast", "temperature", "climate", "rain", "snow", "packing"))
    itinerary_requested = any(word in q for word in ("itinerary", "trip", "travel plan", "plan my", "plan a", "day-by-day", "things to do"))

    constraints = _extract_trip_constraints(query)
    has_budget = bool(constraints.get("budget"))

    if flight_requested and not itinerary_requested:
        selected, request_type = ["flight_agent"], "flight_only"
    elif hotel_requested and not itinerary_requested:
        selected, request_type = ["hotel_agent"], "hotel_only"
    elif weather_requested and not itinerary_requested:
        selected, request_type = ["weather_agent"], "weather_only"
    elif itinerary_requested:
        selected = ["flight_agent", "hotel_agent"]
        if has_budget or any(word in q for word in ("budget", "under ", "cost", "price", "affordable", "lakh", "rupee", "inr", "usd", "$")):
            selected.append("budget_agent")
        selected.append("itinerary_agent")
        request_type = "itinerary_planning"
    else:
        selected, request_type = ["itinerary_agent"], "itinerary_planning"

    return {
        "request_type": request_type,
        "selected_agents": list(dict.fromkeys(selected)),
        "trip_constraints": constraints,
        "reasoning": "Used deterministic intent routing and constraint extraction.",
    }


# ============================================================
# SUPERVISOR AGENT
# ============================================================
@traceable(name="Supervisor Agent", run_type="chain")
def supervisor_agent(state: TravelState):
    query = state["user_query"]

    # --------------------------------------------------------
    # INPUT GUARDRAIL
    # --------------------------------------------------------
    guardrail_prompt = get_prompt(guardrail, query=query)
    try:
        guardrail_result = _structured_invoke(
            GuardrailOutput,
            "You are an input validation guardrail. Classify the request as travel-related or not.",
            guardrail_prompt,
        )
    except Exception as exc:
        print(f"Guardrail structured output failed; using conservative keyword check: {exc}")
        travel_terms = (
            "trip", "travel", "flight", "hotel", "holiday", "vacation",
            "itinerary", "destination", "airport", "tour", "visit",
        )
        looks_travel_related = any(term in query.lower() for term in travel_terms)
        guardrail_result = GuardrailOutput(
            allowed=looks_travel_related,
            reason="" if looks_travel_related else "I can only help with travel-related requests.",
        )
    print("\n========== GUARDRAIL STRUCTURED RESPONSE ==========")
    print(guardrail_result.model_dump_json(indent=2))
    print("===================================================\n")

    # --------------------------------------------------------
    # GUARDRAIL DECISION
    # --------------------------------------------------------

    if not guardrail_result.allowed:
        reason = guardrail_result.reason or "Request rejected by input guardrail."

        return {
            "selected_agents": [],
            "trip_constraints": {},
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [
                AIMessage(
                    content=f"Guardrail blocked request: {reason}"
                )
            ],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    try:
        parsed = _structured_invoke(
            SupervisorOutput,
            "You route work to specialist travel agents. Choose only useful agents and extract constraints.",
            get_prompt(supervisor, query=query),
        )
    except Exception as exc:
        print(f"Supervisor structured output failed; using deterministic extraction: {exc}")
        fallback = _fallback_supervisor(query)
        parsed = SupervisorOutput.model_validate(fallback)
    print("\n========== SUPERVISOR STRUCTURED RESPONSE ==========")
    print(parsed.model_dump_json(indent=2))
    print("=====================================================\n")

    allowed_agents = {"flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"}
    selected = [agent for agent in parsed.selected_agents if agent in allowed_agents]

    # Start with model-extracted fields, then fill only missing values deterministically.
    trip_constraints = parsed.trip_constraints.model_dump()
    extracted = _extract_trip_constraints(query)
    for key, value in extracted.items():
        current = trip_constraints.get(key)
        if (current is None or current == "" or current == []) and value not in ("", [], None):
            trip_constraints[key] = value

    request_type = parsed.request_type
    exclusive_routes = {
        "flight_only": ["flight_agent"],
        "hotel_only": ["hotel_agent"],
        "weather_only": ["weather_agent"],
        "budget_only": ["budget_agent"],
    }

    if request_type in exclusive_routes:
        selected = exclusive_routes[request_type]
    elif request_type == "itinerary_planning":
        # Full itinerary requests require transport and accommodation research.
        selected = ["flight_agent", "hotel_agent"]
        if trip_constraints.get("budget"):
            selected.append("budget_agent")
        selected.append("itinerary_agent")
    elif request_type == "multi_service" and not selected:
        selected = _fallback_supervisor(query)["selected_agents"]

    # If the model returned a useless/empty route, use deterministic routing.
    if not selected:
        fallback = _fallback_supervisor(query)
        selected = fallback["selected_agents"]
        if not any(trip_constraints.values()):
            trip_constraints = fallback["trip_constraints"]
        reasoning = fallback["reasoning"]
    else:
        reasoning = parsed.reasoning or "Supervisor intent and constraints extracted."

    trip_constraints = normalize_trip_dates(trip_constraints)

    # Re-evaluate full-itinerary requirements after merging extracted constraints.
    if request_type == "itinerary_planning":
        selected = ["flight_agent", "hotel_agent"]
        if trip_constraints.get("budget"):
            selected.append("budget_agent")
        selected.append("itinerary_agent")

    return {
        "selected_agents": selected,
        "trip_constraints": trip_constraints,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        # Allowed-request path makes one guardrail and one supervisor LLM call.
        "llm_calls": state.get("llm_calls", 0) + 2,
    }


# ============================================================
# FLIGHT AGENT
# ============================================================
@traceable(name="Flight Agent", run_type="chain")
async def flight_agent(state: TravelState):
    query = state["user_query"]
    constraints = state["trip_constraints"]

    origin_input = constraints.get("origin", "").strip()
    destination_input = constraints.get("destination", "").strip()
    departure_date = constraints.get("departure_date", "").strip()
    return_date = constraints.get("return_date", "").strip()
    destination_country=constraints.get("destination_country", "").strip()
    destination_airport_iata=constraints.get("destination_airport_iata", "").strip()

    print("\n========== FLIGHT AGENT INPUT ==========")
    print("Query:", query)
    print("Origin:", origin_input)
    print("Destination:", destination_input)
    print("Departure date:", departure_date)
    print("Return date:", return_date)
    print("Destination country:", destination_country)
    print("========================================\n")

    # ------------------------------------------------------------
    # Required information
    # ------------------------------------------------------------

    if not origin_input or not destination_input:
        return {"flight_results": "I need both the departure location and destination to search for flights.", "flight_options": [], "messages": [AIMessage(content="Flight search requires origin and destination.")], "llm_calls": state.get("llm_calls", 0)}
    if not departure_date:
        return {"flight_results": "I need a specific departure date to search live flight options. Please provide the departure date.", "flight_options": [], "messages": [AIMessage(content="Flight search requires a departure date.")], "llm_calls": state.get("llm_calls", 0)}

    if not return_date:
        duration_text = str(constraints.get("duration", "")).strip()
        duration_match = re.search(r"(\d+)\s*(?:-\s*)?(?:day|days|night|nights)\b", duration_text.lower())
        if not duration_match:
            duration_match = re.search(r"(\d+)\s*(?:-\s*)?(?:day|days|night|nights)\b", query.lower())
        if duration_match:
            try:
                start = datetime.strptime(departure_date, "%Y-%m-%d")
                return_date = (start + timedelta(days=int(duration_match.group(1)))).strftime("%Y-%m-%d")
            except ValueError:
                pass
    if not return_date:
        return {"flight_results": "I have the departure date, but I need either a return date or a trip duration to search round-trip flights.", "flight_options": [], "messages": [AIMessage(content="Return date could not be determined.")], "llm_calls": state.get("llm_calls", 0)}

    constraints["return_date"] = return_date

    # ------------------------------------------------------------
    # Resolve city / country / airport -> real IATA codes
    # ------------------------------------------------------------

    try:
        origin_airports = resolve_airports(origin_input, max_results=2)
        destination_airports = resolve_airports(destination_input, destination_country=destination_country, destination_airport_iata=destination_airport_iata)
    except Exception as exc:
        print(f"Airport resolution failed: {type(exc).__name__}: {exc}")
        return {"flight_results": "I could not resolve the departure or destination to a valid airport. Please provide a city or airport name.", "flight_options": [], "messages": [AIMessage(content="Airport resolution failed.")], "llm_calls": state.get("llm_calls", 0)}

    if not origin_airports:
        return {"flight_results": f"I couldn't find a suitable airport for '{origin_input}'. Please provide a city, airport name, or IATA code.", "flight_options": [], "messages": [AIMessage(content="Origin airport could not be resolved.")], "llm_calls": state.get("llm_calls", 0)}
    if not destination_airports:
        return {"flight_results": f"I couldn't find a suitable airport for '{destination_input}'. Please provide a destination city, airport name, or IATA code.", "flight_options": [], "messages": [AIMessage(content="Destination airport could not be resolved.")], "llm_calls": state.get("llm_calls", 0)}

    def _usable_flight_result(raw_result: Any) -> tuple[bool, str]:
        text = _tool_result_text(raw_result).strip()
        if not text or getattr(raw_result, "status", None) == "error":
            return False, ""
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and (payload.get("error") or payload.get("status") == "error"):
                return False, ""
        except (TypeError, json.JSONDecodeError):
            pass
        return True, text

    round_trip_results = []
    raw_round_trip_payloads = []
    max_combinations = 8
    combinations = [(oa, da) for oa in origin_airports for da in destination_airports][:max_combinations]

    for origin_airport, destination_airport in combinations:
        origin_code, destination_code = origin_airport.iata, destination_airport.iata
        try:
            raw_result = await search_round_trip_flights(
                origin=origin_code, destination=destination_code,
                departure_date=departure_date, return_date=return_date,
                adults=1, seat_type="economy", max_stops=2,
                return_cheapest_only=False, max_results=10, compact_mode=True,
            )
            usable, result_text = _usable_flight_result(raw_result)
            if usable:
                raw_round_trip_payloads.append({
                    "__direction__": "round_trip",
                    "__origin__": origin_code,
                    "__destination__": destination_code,
                    "__payload__": raw_result.data if hasattr(raw_result, "data") else raw_result,
                })
                round_trip_results.append(
                    f"### Round trip: {origin_code} -> {destination_code}\n"
                    f"Origin airport: {origin_airport.name}\nDestination airport: {destination_airport.name}\n"
                    f"Departure: {departure_date}\nReturn: {return_date}\n{result_text}"
                )
        except Exception as exc:
            print(f"Round-trip search failed for {origin_code} -> {destination_code}: {type(exc).__name__}: {exc}")

    fallback_one_way_results = []
    raw_fallback_payloads = []
    if not round_trip_results:
        for origin_airport, destination_airport in combinations:
            origin_code, destination_code = origin_airport.iata, destination_airport.iata
            outbound_text = return_text = ""
            try:
                raw_outbound = await search_one_way_flights(
                    origin=origin_code, destination=destination_code, date=departure_date,
                    adults=1, seat_type="economy", return_cheapest_only=False,
                    max_results=10, compact_mode=True,
                )
                outbound_usable, outbound_text = _usable_flight_result(raw_outbound)
                if outbound_usable:
                    raw_fallback_payloads.append({
                        "__direction__": "outbound",
                        "__origin__": origin_code,
                        "__destination__": destination_code,
                        "__payload__": raw_outbound.data if hasattr(raw_outbound, "data") else raw_outbound,
                    })
                else:
                    outbound_text = ""

            except Exception as exc:
                print(f"Outbound search failed {origin_code}->{destination_code}: {type(exc).__name__}: {exc}")
            try:
                raw_return = await search_one_way_flights(
                    origin=destination_code, destination=origin_code, date=return_date,
                    adults=1, seat_type="economy", return_cheapest_only=False,
                    max_results=10, compact_mode=True,
                )
                return_usable, return_text = _usable_flight_result(raw_return)
                if return_usable:
                    raw_fallback_payloads.append({
                        "__direction__": "return",
                        "__origin__": destination_code,
                        "__destination__": origin_code,
                        "__payload__": raw_return.data if hasattr(raw_return, "data") else raw_return,
                    })
                else:
                    return_text = ""
            except Exception as exc:
                print(f"Return search failed {destination_code}->{origin_code}: {type(exc).__name__}: {exc}")
            if outbound_text or return_text:
                fallback_one_way_results.append(
                    f"### One-way fallback: {origin_code} <-> {destination_code}\n"
                    f"Origin airport: {origin_airport.name}\nDestination airport: {destination_airport.name}\n\n"
                    f"**Outbound ({departure_date}): {origin_code} -> {destination_code}**\n"
                    f"{outbound_text or 'No outbound flight data available.'}\n\n"
                    f"**Return ({return_date}): {destination_code} -> {origin_code}**\n"
                    f"{return_text or 'No return flight data available.'}"
                )

    # ------------------------------------------------------------
    # Choose what to send to the LLM.
    #
    # Round-trip results ALWAYS win. One-way results are used only
    # when no usable round-trip result exists.
    # ------------------------------------------------------------

    if round_trip_results:
        combined_flight_data = "\n\n".join(round_trip_results)
        search_mode = "round_trip"
    elif fallback_one_way_results:
        combined_flight_data = "\n\n".join(fallback_one_way_results)
        search_mode = "one_way_fallback"
    else:
        combined_flight_data = "No usable flight results were returned for the requested airport combinations."
        search_mode = "none"

    raw_payloads = raw_round_trip_payloads or raw_fallback_payloads
    flight_options = rank_flight_options(normalize_flight_options(raw_payloads, search_mode))
    for index, option in enumerate(flight_options, start=1):
        option["id"] = f"flight-{index}"

    formatting_llm_calls = 0
    if flight_options:
        result = format_flight_options(flight_options, departure_date=departure_date, return_date=return_date)
    else:
        flight_prompt = get_prompt(
            flight, query=query, constraints=constraints, origin_input=origin_input,
            origin_airports=[a.iata for a in origin_airports], destination_input=destination_input,
            destination_airports=[a.iata for a in destination_airports], departure_date=departure_date,
            return_date=return_date, search_mode=search_mode, combined_flight_data=combined_flight_data[:16000],
        )
        formatting_llm_calls = 1
        try:
            result = await _llm_text_async(
                "You are a flight search and comparison specialist. Use only verified MCP data; never fabricate details.",
                flight_prompt,
            )
        except Exception as exc:
            print(f"Flight formatting failed: {type(exc).__name__}: {exc}")
            result = combined_flight_data

    return {
        "flight_results": result,
        "flight_options": flight_options,
        "messages": [AIMessage(content="Flight agent completed.")],
        "llm_calls": state.get("llm_calls", 0) + formatting_llm_calls,
    }


# ============================================================
# HOTEL AGENT
# ============================================================

import json


def extract_hotel_properties(data):
    """Recursively locate the HasData properties list."""

    if hasattr(data, "model_dump"):
        data = data.model_dump()

    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            return []

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "text" in item:
                found = extract_hotel_properties(item["text"])
                if found:
                    return found

            found = extract_hotel_properties(item)
            if found:
                return found

        return []

    if not isinstance(data, dict):
        return []

    # Found the actual hotel properties.
    properties = data.get("properties")
    if isinstance(properties, list):
        return properties

    # Search common response wrapper keys.
    for key in ("json", "data", "result", "content"):
        if key in data:
            found = extract_hotel_properties(data[key])
            if found:
                return found

    return []


def compact_hotel_results(properties, limit=8):
    return rank_hotel_options(compact_hotel_options(properties, limit=limit))


def format_hotel_markdown(hotels, check_in, check_out):
    if not hotels:
        return "No hotel options were found."
    lines = [f"## Hotel options ({check_in} to {check_out})", f"Showing {len(hotels)} shortlisted hotels."]
    for index, hotel in enumerate(hotels, start=1):
        total, nightly = hotel.get("total_price"), hotel.get("nightly_price")
        total_text = f"₹{total:,.0f}" if total is not None else "Price not provided"
        nightly_text = f"₹{nightly:,.0f}" if nightly is not None else "Price not provided"
        lines.append(f"""
### {index}. {hotel.get('name', 'Unknown hotel')}
- **Total stay:** {total_text}
- **Per night:** {nightly_text}
- **Rating:** {hotel.get('rating') or 'Not available'}
- **Reviews:** {hotel.get('reviews') or 'Not available'}
- **Category:** {hotel.get('hotel_class') or 'Not available'}
- **Location:** {hotel.get('location') or 'Not provided'}
- **Amenities:** {', '.join(hotel.get('amenities') or []) or 'Not specified'}
- **Description:** {hotel.get('description') or 'Not provided'}
- **Website:** {hotel.get('link') or 'Not available'}
- **Recommendation score:** {hotel.get('score', 'Not available')}/100
""")
    return "\n".join(lines)

@traceable(name="Hotel Agent", run_type="chain")
async def hotel_agent(state: TravelState):

    constraints = state.get("trip_constraints", {})

    destination = constraints.get("destination", "")
    check_in = constraints.get("departure_date", "")
    check_out = constraints.get("return_date", "")

    if not destination or not check_in or not check_out:
        return {"hotel_results": "Destination and check-in/check-out dates are required.", "hotel_options": []}
    try:
        result = await search_google_hotels(destination=destination, check_in=check_in, check_out=check_out, adults=1, currency="INR")
        if result.status != "ok":
            raise RuntimeError(result.error or "Google Hotels search failed")
        properties = extract_hotel_properties(result.data)
        print("EXTRACTED HOTEL COUNT:", len(properties))
        hotel_options = compact_hotel_results(properties, limit=8)
        hotel_markdown = format_hotel_markdown(hotel_options, check_in, check_out)
        return {"hotel_results": hotel_markdown, "hotel_options": hotel_options, "messages": [AIMessage(content="Hotel search completed.")]}
    except Exception as exc:
        print(f"Hotel search error: {exc}")
        return {"hotel_results": "Hotel search is currently unavailable.", "hotel_options": [], "messages": [AIMessage(content="Hotel search failed.")]}


@traceable(name="Weather Agent", run_type="chain")
async def weather_agent(state: TravelState):

    city = _get_weather_city(state)

    print("\n========== WEATHER AGENT INPUT ==========")
    print("User query:", state.get("user_query"))
    print("Extracted city:", city)
    print("=========================================\n")

    if not city:
        result = "Please specify a city for the weather search."
        return {"weather_results": result, "messages": [AIMessage(content=result)]}
    try:
        weather_data = await current_weather(city)
    except Exception as exc:
        print(f"Current weather lookup failed: {exc}")
        weather_data = "Current weather data unavailable."

    try:
        forecast_data = await forecast(city)
    except Exception as exc:
        print(f"Forecast lookup failed: {exc}")
        forecast_data = "Forecast data unavailable."
    result = _format_weather_response(weather_data, forecast_data)
    return {"weather_results": result, "messages": [AIMessage(content="Weather agent completed.")]}


def option_recommendation_node(state: TravelState):
    flight_options = state.get("flight_options") or []
    hotel_options = state.get("hotel_options") or []
    round_trip = [x for x in flight_options if x.get("direction") == "round_trip" and x.get("selectable")]
    outbound = [x for x in flight_options if x.get("direction") == "outbound" and x.get("selectable")]
    returning = [x for x in flight_options if x.get("direction") == "return" and x.get("selectable")]
    priced_hotels = [x for x in hotel_options if x.get("total_price") is not None]
    recommendable_hotels = priced_hotels or [x for x in hotel_options if x.get("rating") is not None]

    def has_score(option):
        return any(value is not None for value in (option.get("score_breakdown") or {}).values())

    recommended_flight = round_trip[0] if round_trip and has_score(round_trip[0]) else None
    recommended_outbound = outbound[0] if outbound and has_score(outbound[0]) else None
    recommended_return = returning[0] if returning and has_score(returning[0]) else None
    recommended_hotel = recommendable_hotels[0] if recommendable_hotels else None

    budget = (state.get("trip_constraints") or {}).get("budget")
    budget_flights = round_trip
    if not round_trip and outbound and returning:
        budget_flights = pair_one_way_flights(outbound, returning)
    combinations = budget_candidate_combinations(
        budget_flights, priced_hotels, budget,
        flexibility=state.get("budget_flexibility", 0.15),
    )
    if combinations:
        best = combinations[0]
        hotel_map = {x.get("id"): x for x in hotel_options}
        recommended_hotel = hotel_map.get(best.get("hotel_id"), recommended_hotel)
        if best.get("outbound_flight_id") and best.get("return_flight_id"):
            out_map = {x.get("id"): x for x in outbound}
            ret_map = {x.get("id"): x for x in returning}
            recommended_outbound = out_map.get(best["outbound_flight_id"], recommended_outbound)
            recommended_return = ret_map.get(best["return_flight_id"], recommended_return)
        else:
            flight_map = {x.get("id"): x for x in round_trip}
            recommended_flight = flight_map.get(best.get("flight_id"), recommended_flight)

    selectable_hotels = [x for x in hotel_options if x.get("name") and x.get("name") != "Unknown hotel"]
    requires_selection = bool(
        "itinerary_agent" in (state.get("selected_agents") or [])
        and (round_trip or outbound or returning or selectable_hotels)
    )
    return {
        "recommended_flight": recommended_flight,
        "recommended_outbound_flight": recommended_outbound,
        "recommended_return_flight": recommended_return,
        "recommended_hotel": recommended_hotel,
        "budget_candidate_combinations": combinations,
        "recommendation_notes": {
            "budget": "Comparable flight + hotel combinations are available within the flexible budget." if combinations else "No comparable subtotal could be confirmed; prices or currencies may be missing, or all combinations exceed the limit.",
            "flight": "Ranked using provider-returned price, duration and stop information only; no airline or time preference was assumed.",
            "hotel": "Ranked using provider-returned total price, guest rating and review count; missing fields were not invented.",
        },
        "options_selection_required": requires_selection,
    }


def human_option_selection_agent(state: TravelState):
    selection = interrupt({
        "kind": "option_selection",
        "question": "Choose your flight and hotel, or keep the AI recommendations.",
        "flight_options": state.get("flight_options", []),
        "hotel_options": state.get("hotel_options", []),
        "recommended_flight": state.get("recommended_flight"),
        "recommended_outbound_flight": state.get("recommended_outbound_flight"),
        "recommended_return_flight": state.get("recommended_return_flight"),
        "recommended_hotel": state.get("recommended_hotel"),
        "budget_candidate_combinations": state.get("budget_candidate_combinations", []),
    })
    selection = selection if isinstance(selection, dict) else {}
    flights = state.get("flight_options") or []
    hotels = state.get("hotel_options") or []
    flight_map = {x.get("id"): x for x in flights}
    hotel_map = {x.get("id"): x for x in hotels}
    round_trip = [x for x in flights if x.get("direction") == "round_trip" and x.get("selectable")]
    outbound = [x for x in flights if x.get("direction") == "outbound" and x.get("selectable")]
    returning = [x for x in flights if x.get("direction") == "return" and x.get("selectable")]

    selected_flight = selected_outbound = selected_return = selected_hotel = None
    if round_trip:
        option_id = selection.get("flight_id") or (state.get("recommended_flight") or {}).get("id") or round_trip[0].get("id")
        selected_flight = flight_map.get(option_id)
        if selected_flight is None:
            raise ValueError("Selected flight was not among the fetched candidates.")
    else:
        if outbound:
            option_id = selection.get("outbound_flight_id") or (state.get("recommended_outbound_flight") or {}).get("id") or outbound[0].get("id")
            selected_outbound = flight_map.get(option_id)
            if selected_outbound is None:
                raise ValueError("Selected outbound flight was not among the fetched candidates.")
        if returning:
            option_id = selection.get("return_flight_id") or (state.get("recommended_return_flight") or {}).get("id") or returning[0].get("id")
            selected_return = flight_map.get(option_id)
            if selected_return is None:
                raise ValueError("Selected return flight was not among the fetched candidates.")

    if hotels:
        option_id = selection.get("hotel_id") or (state.get("recommended_hotel") or {}).get("id") or hotels[0].get("id")
        selected_hotel = hotel_map.get(option_id)
        if selected_hotel is None:
            raise ValueError("Selected hotel was not among the fetched candidates.")

    return {
        "selected_flight": selected_flight,
        "selected_outbound_flight": selected_outbound,
        "selected_return_flight": selected_return,
        "selected_hotel": selected_hotel,
        "options_selection_required": False,
        "messages": [AIMessage(content="User confirmed flight and hotel options.")],
    }


@traceable(name="Budget Agent", run_type="chain")
def budget_agent(state: TravelState):

    print("\n========== BUDGET AGENT INPUT ==========")
    print("Trip Constraints:", state.get("trip_constraints"))
    print("Selected flight:", state.get("selected_flight"))
    print("Selected hotel:", state.get("selected_hotel"))
    print("Weather Results:", state.get("weather_results"))
    print("========================================\n")

    selected_flights = {
        "round_trip": state.get("selected_flight"),
        "outbound": state.get("selected_outbound_flight"),
        "return": state.get("selected_return_flight"),
    }
    selected_flights = {k: v for k, v in selected_flights.items() if v}
    selected_hotel = state.get("selected_hotel")
    flight_context = json.dumps(selected_flights, ensure_ascii=False) if selected_flights else state.get("flight_results", "")
    hotel_context = json.dumps([selected_hotel], ensure_ascii=False) if selected_hotel else json.dumps(state.get("hotel_options", []), ensure_ascii=False)

    budget_prompt = get_prompt(
        budget,
        user_query=state.get("user_query", ""),
        trip_constraints=state.get("trip_constraints", {}),
        flight_results=flight_context,
        hotel_context=hotel_context,
        weather_results=state.get("weather_results", ""),
        budget_flexibility=round(float(state.get("budget_flexibility", 0.15)) * 100),
        budget_candidate_combinations=json.dumps(state.get("budget_candidate_combinations", []), ensure_ascii=False),
    )
    result = _llm_text(
        "You are a practical travel budget analyst. Analyze affordability only; do not create an itinerary or independently plan flights/hotels.",
        budget_prompt,
    )
    return {
        "budget_results": result,
        "messages": [AIMessage(content="Budget agent completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# ============================================================
# ITINERARY AGENT
# ============================================================

@traceable(name="Itinerary Agent", run_type="chain")
def itinerary_agent(state: TravelState):
    selected_flights = {
        "round_trip": state.get("selected_flight"),
        "outbound": state.get("selected_outbound_flight"),
        "return": state.get("selected_return_flight"),
    }
    selected_flights = {k: v for k, v in selected_flights.items() if v}
    selected_hotel = state.get("selected_hotel")

    itinerary_prompt = get_prompt(
        itinerary,
        user_query=state.get("user_query", ""),
        trip_constraints=state.get("trip_constraints", {}),
        selected_flights=selected_flights,
        flight_results=state.get("flight_results", ""),
        selected_hotels=[selected_hotel] if selected_hotel else [],
        weather_results=state.get("weather_results", ""),
        budget_results=state.get("budget_results", ""),
    )
    itinerary_prompt += """

OUTPUT FORMATTING REQUIREMENTS — FOLLOW EXACTLY:
- Use valid Markdown only.
- Organize the response under headings: Day 1, Day 2, etc.
- Under each day, use exactly one Markdown table with exactly TWO columns:
  | Time | Activity |
  |---|---|
- Put exactly one schedule item on each table row.
- Do not create extra/empty columns. Do not put multiple schedule items in one row.
- Do not write pipe-separated schedules as a paragraph or inline text.
- Do not use HTML tables, code fences, or nested tables.
- Keep notes and estimates outside the table as ordinary bullets.
- Ensure every table row has exactly two cells and every table is complete.
"""
    result = _llm_text(
        "You are an expert itinerary planner. Use the user's selected travel options exactly. "
        "Return clean, consistently formatted Markdown. For each day, use a two-column "
        "Time/Activity Markdown table with one activity per row. Never emit pipe-separated "
        "schedule items in a paragraph.",
        itinerary_prompt,
    )
    approval_request = f"Please review this draft travel plan.\n\n{result}\n\nReply with approval or feedback."
    return {
        "itinerary": result,
        "approval_request": approval_request,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# ============================================================
# HUMAN APPROVAL AGENT
# ============================================================

@traceable(name="Human Approval Agent", run_type="chain")
def human_approval_agent(state: TravelState):
    feedback = interrupt({
        "question": "Do you approve this itinerary?",
        "draft_itinerary": state.get("itinerary", ""),
        "approval_request": state.get("approval_request", ""),
        "expected_response": {"approved": True, "feedback": "Optional feedback for revision"},
    })
    feedback = feedback if isinstance(feedback, dict) else {}
    approved = bool(feedback.get("approved", False))
    human_feedback = str(feedback.get("feedback", ""))

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }


# ============================================================
# FINAL RESPONSE AGENT
# ============================================================
@traceable(name="Final Response Agent", run_type="chain")
def final_response_agent(state: TravelState):

    print("\n========== FINAL AGENT INPUT ==========")
    print("Approved:", state.get("approved"))
    print("Feedback:", state.get("human_feedback"))
    print("=======================================\n")

    if state["approved"]:
        prompt = get_prompt(final_response_approved, itinerary=state.get("itinerary", ""), budget_results=state.get("budget_results", ""))
    else:
        prompt = get_prompt(final_response_rejected, user_query=state.get("user_query", ""), itinerary=state.get("itinerary", ""), human_feedback=state.get("human_feedback", ""), budget_results=state.get("budget_results", ""))
    result = _llm_text("You produce final user-ready travel plans.", prompt)
    return {
        "final_response": result,
        "messages": [AIMessage(content=result)],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }