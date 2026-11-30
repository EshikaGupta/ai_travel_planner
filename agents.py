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
    compact_hotel_options,
    rank_flight_options,
    rank_hotel_options,
    budget_candidate_combinations,
    format_flight_options,
    pair_one_way_flights,
)

def _format_weather_response(current_data, forecast_data):

    current_text = _tool_result_text(current_data)
    forecast_text = _tool_result_text(forecast_data)

    try:
        current = json.loads(current_text)
        forecast = json.loads(forecast_text)
    except (json.JSONDecodeError, TypeError):
        return f"""
### Current Weather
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
        return "\n".join(
            text for text in (_content_to_text(item) for item in content) if text
        )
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
    """Use provider-native structured output, with a safe text fallback."""
    model = _get_llm()

    try:
        structured_model = model.with_structured_output(
            model_class,
            include_raw=True,
        )
        result = structured_model.invoke(
            [
                SystemMessage(content=system),
                HumanMessage(content=prompt),
            ]
        )

        parsed = result.get("parsed") if isinstance(result, dict) else None
        parsing_error = result.get("parsing_error") if isinstance(result, dict) else None

        if parsed is not None and not parsing_error:
            return parsed

        print("Structured output parsing failed; falling back to text JSON parsing.")
        if parsing_error:
            print(type(parsing_error).__name__, str(parsing_error))

        raw = result.get("raw") if isinstance(result, dict) else result
        raw_text = _content_to_text(getattr(raw, "content", raw)).strip()

        if raw_text:
            return _json_fallback(raw_text, model_class)

    except Exception as exc:
        print(
            f"Structured output unavailable: "
            f"{type(exc).__name__}: {exc}"
        )

    # Explicit JSON fallback
    fallback_prompt = f"""
    {system}

    {prompt}

    IMPORTANT OUTPUT REQUIREMENTS:
    - Return ONLY one valid JSON object.
    - Do not use Markdown.
    - Do not use bold formatting.
    - Do not add explanations before or after the JSON.
    - Use double quotes around all JSON keys and string values.
    - Use null for missing values.
    """

    raw_text = _llm_text(
        "You are a strict JSON generator. Return valid JSON only.",
        fallback_prompt,
    )

    return _json_fallback(raw_text, model_class)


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
        match = re.search(
            r"(\d+)\s*(?:-\s*)?(?:day|days|night|nights)\b",
            duration.lower(),
        )

        if match:
            try:
                days = int(match.group(1))
                departure_dt = datetime.strptime(
                    departure, "%Y-%m-%d"
                )
                constraints["return_date"] = (
                    departure_dt + timedelta(days=days)
                ).strftime("%Y-%m-%d")

            except ValueError:
                print("Could not derive return date.")

    return constraints

def _fallback_supervisor(query: str) -> dict:
    """Deterministic fallback that preserves the user's primary intent."""
    q = query.lower()

    flight = any(word in q for word in (
        "flight", "flights", "fly", "flying", "airfare",
        "airline", "airport", "nonstop", "non-stop", "direct flight",
    ))
    hotel = any(word in q for word in (
        "hotel", "hotels", "stay", "accommodation", "resort",
        "where to stay",
    ))
    weather = any(word in q for word in (
        "weather", "forecast", "temperature", "climate", "rain",
        "snow", "packing",
    ))
    itinerary = any(word in q for word in (
        "itinerary", "trip plan", "travel plan", "plan my trip",
        "plan a trip", "day-by-day", "days in", "things to do",
    ))

    # Explicit single-service requests always stay single-service.
    # A price/budget constraint does NOT activate budget_agent for a
    # flight/hotel/weather request.
    if flight and not itinerary:
        selected = ["flight_agent"]
        request_type = "flight_only"
    elif hotel and not itinerary:
        selected = ["hotel_agent"]
        request_type = "hotel_only"
    elif weather and not itinerary:
        selected = ["weather_agent"]
        request_type = "weather_only"
    elif itinerary:
        selected = ["itinerary_agent"]
        if flight:
            selected.insert(0, "flight_agent")
        if hotel:
            selected.insert(-1, "hotel_agent")
        if weather:
            selected.insert(-1, "weather_agent")
        if any(word in q for word in (
            "budget", "under ", "cost", "price", "affordable",
            "lakh", "rupee", "inr", "usd", "$",
        )):
            selected.insert(-1, "budget_agent")
        request_type = "itinerary_planning"
    else:
        selected = ["itinerary_agent"]
        request_type = "itinerary_planning"

    destination = ""
    origin = ""
    if " from " in q and " to " in q:
        origin = query.lower().split(" from ", 1)[1].split(" to ", 1)[0].strip()
        destination = query.lower().split(" to ", 1)[1].split(" under ", 1)[0].split(" in ", 1)[0].strip()
    else:
        for marker in (" to ", " in ", " for "):
            if marker in q:
                destination = query.lower().split(marker, 1)[1].split(" under ", 1)[0].split(" for ", 1)[0].strip()
                break

    return {
        "request_type": request_type,
        "selected_agents": list(dict.fromkeys(selected)),
        "trip_constraints": {
            "destination": destination,
            "origin": origin,
            "duration": "",
            "budget": "",
            "departure_date": "",
            "return_date": "",
            "travel_style": "",
            "special_preferences": [],
        },
        "reasoning": "Used deterministic intent routing because structured supervisor output was unavailable.",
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

    guardrail_result = _structured_invoke(
        GuardrailOutput,
        "You are an input validation guardrail. Classify the request as travel-related or not.",
        guardrail_prompt,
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

    # --------------------------------------------------------
    # SUPERVISOR LOGIC
    # --------------------------------------------------------
    supervisor_prompt = get_prompt(supervisor, query=query)

    parsed = _structured_invoke(
        SupervisorOutput,
        "You route work to specialist travel agents. Choose only useful agents and extract constraints.",
        supervisor_prompt,
    )

    print("\n========== SUPERVISOR STRUCTURED RESPONSE ==========")
    print(parsed.model_dump_json(indent=2))
    print("=====================================================\n")

    # --------------------------------------------------------
    # Defensive validation
    # --------------------------------------------------------

    allowed_agents = {
        "flight_agent",
        "hotel_agent",
        "weather_agent",
        "budget_agent",
        "itinerary_agent",
    }

    selected = [
        agent
        for agent in parsed.selected_agents
        if agent in allowed_agents
    ]

    # Enforce the supervisor's primary-intent contract in code.
    # This prevents a model from activating budget/itinerary merely because
    # those words appear as constraints in a single-service request.
    exclusive_routes = {
        "flight_only": ["flight_agent"],
        "hotel_only": ["hotel_agent"],
        "weather_only": ["weather_agent"],
        "budget_only": ["budget_agent"],
    }

    if parsed.request_type in exclusive_routes:
        selected = exclusive_routes[parsed.request_type]

    elif parsed.request_type == "itinerary_planning":
        # Itinerary planning must actually include itinerary_agent.
        selected = [agent for agent in selected if agent != "itinerary_agent"]
        selected.append("itinerary_agent")

    # Never let an empty/invalid structured response silently run every agent.
    if not selected:
        fallback = _fallback_supervisor(query)
        selected = fallback["selected_agents"]
        trip_constraints = fallback["trip_constraints"]
        reasoning = fallback["reasoning"]
    else:
        trip_constraints = parsed.trip_constraints.model_dump()
        reasoning = parsed.reasoning
    trip_constraints = normalize_trip_dates(trip_constraints)

    # For a complete trip request with a route and usable dates, fetch flight
    # and hotel options as part of the first result screen. This is deterministic
    # routing; it does not add another LLM call.
    if parsed.request_type == "itinerary_planning":
        has_route = bool(
            trip_constraints.get("origin") and trip_constraints.get("destination")
        )
        has_dates = bool(
            trip_constraints.get("departure_date")
            and (
                trip_constraints.get("return_date")
                or trip_constraints.get("duration")
            )
        )
        if has_route and has_dates:
            for required_agent in ("flight_agent", "hotel_agent"):
                if required_agent not in selected:
                    selected.insert(0, required_agent)

    return {
        "selected_agents": selected,
        "trip_constraints": trip_constraints,
        "supervisor_reasoning": reasoning,
        "messages": [
            AIMessage(
                content="Supervisor created the agent plan."
            )
        ],
        # The allowed-request path invokes the guardrail LLM and supervisor LLM.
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
        result = (
            "I need both the departure location and destination "
            "to search for flights."
        )

        return {
            "flight_results": result,
            "flight_options": [],
            "messages": [
                AIMessage(content="Flight search requires origin and destination.")
            ],
            "llm_calls": state.get("llm_calls", 0),
        }

    if not departure_date:
        result = (
            "I need a specific departure date to search live flight options. "
            "Please provide the departure date."
        )

        return {
            "flight_results": result,
            "messages": [
                AIMessage(content="Flight search requires a departure date.")
            ],
            "llm_calls": state.get("llm_calls", 0),
        }

    # ------------------------------------------------------------
    # Derive return date from trip duration when the user did not
    # explicitly provide one.
    #
    # Example:
    #   7-day trip starting 2026-10-10
    #   -> return date 2026-10-17
    #
    # A "7-day trip" is treated as 7 elapsed days from departure.
    # An explicit return_date always takes precedence.
    # ------------------------------------------------------------

    if not return_date:
        duration_text = str(
            constraints.get("duration", "")
        ).strip()

        duration_match = re.search(
            r"(\d+)\s*(?:-\s*)?(?:day|days|night|nights)\b",
            duration_text.lower(),
        )

        if duration_match:
            trip_duration = int(duration_match.group(1))

            try:
                departure_dt = datetime.strptime(
                    departure_date,
                    "%Y-%m-%d",
                )

                return_dt = departure_dt + timedelta(days=trip_duration)
                return_date = return_dt.strftime("%Y-%m-%d")

                print(
                    "Derived return date from duration:",
                    return_date,
                )

            except ValueError:
                print(
                    "Could not derive return date. Invalid departure date:",
                    departure_date,
                )

    # If the supervisor failed to extract duration, try the original
    # user query as a deterministic backup.
    if not return_date:
        duration_match = re.search(
            r"(\d+)\s*(?:-\s*)?(?:day|days|night|nights)\b",
            query.lower(),
        )

        if duration_match:
            trip_duration = int(duration_match.group(1))

            try:
                departure_dt = datetime.strptime(
                    departure_date,
                    "%Y-%m-%d",
                )

                return_dt = departure_dt + timedelta(days=trip_duration)
                return_date = return_dt.strftime("%Y-%m-%d")

                print(
                    "Derived return date from user query:",
                    return_date,
                )

            except ValueError:
                pass

    # Only ask if neither an explicit return date nor a usable duration
    # exists. A duration-based trip should NEVER trigger this question.
    if not return_date:
        result = (
            "I have the departure date, but I need either a return date "
            "or a trip duration to search round-trip flights."
        )

        return {
            "flight_results": result,
            "messages": [
                AIMessage(content="Return date could not be determined.")
            ],
            "llm_calls": state.get("llm_calls", 0),
        }

    # Keep the derived date in shared state so hotel, budget and itinerary
    # agents all see the same trip dates.
    constraints["return_date"] = return_date

    # ------------------------------------------------------------
    # Resolve city / country / airport -> real IATA codes
    # ------------------------------------------------------------

    try:
        origin_airports = resolve_airports(
            origin_input,
            max_results=2,
        )

        destination_airports = resolve_airports(
            destination_input,
            destination_country=destination_country,
            destination_airport_iata=destination_airport_iata,
        )

    except Exception as exc:
        print(
            f"Airport resolution failed: "
            f"{type(exc).__name__}: {exc}"
        )

        result = (
            "I could not resolve the departure or destination "
            "to a valid airport. Please provide a city or airport name."
        )

        return {
            "flight_results": result,
            "messages": [
                AIMessage(content="Airport resolution failed.")
            ],
            "llm_calls": state.get("llm_calls", 0),
        }

    if not origin_airports:
        result = (
            f"I couldn't find a suitable airport for '{origin_input}'. "
            "Please provide a city, airport name, or IATA code."
        )

        return {
            "flight_results": result,
            "messages": [
                AIMessage(content="Origin airport could not be resolved.")
            ],
            "llm_calls": state.get("llm_calls", 0),
        }

    if not destination_airports:
        result = (
            f"I couldn't find a suitable airport for '{destination_input}'. "
            "Please provide a destination city, airport name, or IATA code."
        )

        return {
            "flight_results": result,
            "messages": [
                AIMessage(content="Destination airport could not be resolved.")
            ],
            "llm_calls": state.get("llm_calls", 0),
        }

    print("\n========== AIRPORT RESOLUTION ==========")
    print(
        "Origin:",
        [(a.iata, a.name) for a in origin_airports],
    )
    print(
        "Destination:",
        [(a.iata, a.name) for a in destination_airports],
    )
    print("========================================\n")

    # ------------------------------------------------------------
    # Helper: determine whether the MCP response actually contains
    # usable flight data. The MCP wrapper can return status="ok"
    # even when the underlying server returns a JSON error object.
    # ------------------------------------------------------------

    def _usable_flight_result(raw_result: Any) -> tuple[bool, str]:
        text = _tool_result_text(raw_result).strip()

        if not text:
            return False, ""

        if getattr(raw_result, "status", None) == "error":
            return False, ""

        try:
            payload = json.loads(text)

            if isinstance(payload, dict):
                if payload.get("error"):
                    return False, ""

                # Some successful MCP responses contain a list/count/data
                # structure. An explicit error is the important failure case.
                if payload.get("status") == "error":
                    return False, ""

        except (TypeError, json.JSONDecodeError):
            # Non-JSON text can still be a valid successful result.
            pass

        return True, text

    # ------------------------------------------------------------
    # 1. PRIMARY SEARCH: ROUND TRIP ONLY
    #
    # Search round-trip combinations first. We do NOT expose one-way
    # results if a valid round-trip result is available.
    # ------------------------------------------------------------

    round_trip_results = []
    raw_round_trip_payloads = []

    max_combinations = 8
    combinations = [
        (origin_airport, destination_airport)
        for origin_airport in origin_airports
        for destination_airport in destination_airports
    ][:max_combinations]

    for origin_airport, destination_airport in combinations:
        origin_code = origin_airport.iata
        destination_code = destination_airport.iata

        try:
            print(
                f"\nSearching ROUND TRIP: "
                f"{origin_code} -> {destination_code}"
            )

            raw_result = await search_round_trip_flights(
                origin=origin_code,
                destination=destination_code,
                departure_date=departure_date,
                return_date=return_date,
                adults=1,
                seat_type="economy",
                max_stops=2,
                return_cheapest_only=False,
                max_results=10,
                compact_mode=True,
            )

            usable, result_text = _usable_flight_result(raw_result)

            if usable:
                raw_round_trip_payloads.append(
                    raw_result.data if hasattr(raw_result, "data") else raw_result
                )
                round_trip_results.append(
                    f"### Round trip: {origin_code} -> {destination_code}\n"
                    f"Origin airport: {origin_airport.name}\n"
                    f"Destination airport: {destination_airport.name}\n"
                    f"Departure: {departure_date}\n"
                    f"Return: {return_date}\n"
                    f"{result_text}"
                )

                print(
                    f"Round-trip data available for "
                    f"{origin_code} -> {destination_code}"
                )
            else:
                print(
                    f"No usable round-trip data for "
                    f"{origin_code} -> {destination_code}"
                )

        except Exception as exc:
            print(
                f"Round-trip search failed for "
                f"{origin_code} -> {destination_code}: "
                f"{type(exc).__name__}: {exc}"
            )

    # ------------------------------------------------------------
    # 2. FALLBACK: TWO ONE-WAY SEARCHES
    #
    # Only run this section if NO usable round-trip result was found.
    #
    # Outbound:
    #   origin -> destination on departure date
    #
    # Return:
    #   destination -> origin on return date
    #
    # We keep the two directions separate so the LLM cannot mistake
    # two unrelated one-way prices for a round-trip fare.
    # ------------------------------------------------------------

    fallback_one_way_results = []
    raw_fallback_payloads = []

    if not round_trip_results:
        print(
            "\n========== ROUND TRIP UNAVAILABLE =========="
        )
        print(
            "No usable round-trip results. "
            "Falling back to outbound + return one-way searches."
        )
        print("=============================================\n")

        # Keep the fallback bounded. We use the same airport combinations
        # as the round-trip attempt, but each successful combination requires
        # two one-way searches.
        for origin_airport, destination_airport in combinations:
            origin_code = origin_airport.iata
            destination_code = destination_airport.iata

            outbound_text = ""
            return_text = ""

            # -----------------------------
            # Outbound
            # -----------------------------
            try:
                print(
                    f"\nSearching ONE WAY OUTBOUND: "
                    f"{origin_code} -> {destination_code} "
                    f"on {departure_date}"
                )

                raw_outbound = await search_one_way_flights(
                    origin=origin_code,
                    destination=destination_code,
                    date=departure_date,
                    adults=1,
                    seat_type="economy",
                    return_cheapest_only=False,
                    max_results=10,
                    compact_mode=True,
                )

                outbound_usable, outbound_text = _usable_flight_result(
                    raw_outbound
                )
                if outbound_usable:
                    raw_fallback_payloads.append({
                        "__direction__": "outbound",
                        "__payload__": raw_outbound.data if hasattr(raw_outbound, "data") else raw_outbound,
                    })

                if not outbound_usable:
                    outbound_text = ""

            except Exception as exc:
                print(
                    f"Outbound one-way search failed for "
                    f"{origin_code} -> {destination_code}: "
                    f"{type(exc).__name__}: {exc}"
                )

            # -----------------------------
            # Return
            # -----------------------------
            try:
                print(
                    f"\nSearching ONE WAY RETURN: "
                    f"{destination_code} -> {origin_code} "
                    f"on {return_date}"
                )

                raw_return = await search_one_way_flights(
                    origin=destination_code,
                    destination=origin_code,
                    date=return_date,
                    adults=1,
                    seat_type="economy",
                    return_cheapest_only=False,
                    max_results=10,
                    compact_mode=True,
                )

                return_usable, return_text = _usable_flight_result(
                    raw_return
                )
                if return_usable:
                    raw_fallback_payloads.append({
                        "__direction__": "return",
                        "__payload__": raw_return.data if hasattr(raw_return, "data") else raw_return,
                    })

                if not return_usable:
                    return_text = ""

            except Exception as exc:
                print(
                    f"Return one-way search failed for "
                    f"{destination_code} -> {origin_code}: "
                    f"{type(exc).__name__}: {exc}"
                )

            # Keep only combinations where at least one direction
            # returned actual usable data.
            if outbound_text or return_text:
                fallback_one_way_results.append(
                    f"### One-way fallback: "
                    f"{origin_code} <-> {destination_code}\n"
                    f"Origin airport: {origin_airport.name}\n"
                    f"Destination airport: {destination_airport.name}\n\n"
                    f"**Outbound ({departure_date}): "
                    f"{origin_code} -> {destination_code}**\n"
                    f"{outbound_text or 'No outbound flight data available.'}\n\n"
                    f"**Return ({return_date}): "
                    f"{destination_code} -> {origin_code}**\n"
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
        combined_flight_data = (
            "No usable flight results were returned for the requested "
            "airport combinations."
        )
        search_mode = "none"

    print("\n========== GOOGLE FLIGHTS RESULT ==========")
    print("Search mode:", search_mode)
    print(combined_flight_data[:16000])
    print("===========================================\n")

    # ------------------------------------------------------------
    # Prefer deterministic formatting whenever structured candidate records
    # could be recovered. The LLM formatter is retained only as a fallback for
    # provider payloads that the normalizer cannot interpret.
    raw_payloads = raw_round_trip_payloads or raw_fallback_payloads
    flight_options = normalize_flight_options(raw_payloads, search_mode)
    flight_options = rank_flight_options(flight_options)
    for option_index, option in enumerate(flight_options, start=1):
        option["id"] = f"flight-{option_index}"

    flight_format_llm_calls = 0
    if flight_options:
        result = format_flight_options(
            flight_options,
            departure_date=departure_date,
            return_date=return_date,
        )
    else:
        flight_prompt = get_prompt(
            flight,
            query=query,
            constraints=constraints,
            origin_input=origin_input,
            origin_airports=[airport.iata for airport in origin_airports],
            destination_input=destination_input,
            destination_airports=[airport.iata for airport in destination_airports],
            departure_date=departure_date,
            return_date=return_date,
            search_mode=search_mode,
            combined_flight_data=combined_flight_data[:16000],
        )
        flight_format_llm_calls = 1
        try:
            result = await _llm_text_async(
                "You are a flight search and comparison specialist. "
                "Use only verified MCP flight data and never fabricate flight details. "
                "Prefer round-trip results; one-way data is fallback only.",
                flight_prompt,
            )
        except Exception as exc:
            print(
                f"Flight result formatting failed: "
                f"{type(exc).__name__}: {exc}"
            )
            result = combined_flight_data

    print("\n========== FLIGHT AGENT OUTPUT ==========")
    print(result)
    print("=========================================\n")

    return {
        "flight_results": result,
        "flight_options": flight_options,
        "messages": [
            AIMessage(content="Flight agent completed.")
        ],
        "llm_calls": state.get("llm_calls", 0) + flight_format_llm_calls,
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
    """Normalize and score the fetched hotel candidates without choosing one."""
    return rank_hotel_options(
        compact_hotel_options(properties, limit=limit)
    )


def format_hotel_markdown(hotels, check_in, check_out):
    """Create concise human-readable hotel results."""
    if not hotels:
        return "No hotel options were found."

    lines = [
        f"## Hotel options ({check_in} to {check_out})",
        f"Showing {len(hotels)} shortlisted hotels.",
    ]
    for index, hotel in enumerate(hotels, start=1):
        total_price = hotel.get("total_price")
        nightly_price = hotel.get("nightly_price")
        total_text = f"₹{total_price:,.0f}" if total_price is not None else "Price not provided"
        nightly_text = f"₹{nightly_price:,.0f}" if nightly_price is not None else "Price not provided"
        lines.append(
            f"""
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
"""
        )
    return "\n".join(lines)


@traceable(name="Hotel Agent", run_type="chain")
async def hotel_agent(state: TravelState):

    constraints = state.get("trip_constraints", {})

    destination = constraints.get("destination", "")
    check_in = constraints.get("departure_date", "")
    check_out = constraints.get("return_date", "")

    if not destination or not check_in or not check_out:
        return {
            "hotel_results": (
                "Destination and check-in/check-out dates are required."
            ),
            "hotel_options": [],
        }

    try:
        result = await search_google_hotels(
            destination=destination,
            check_in=check_in,
            check_out=check_out,
            adults=1,
            currency="INR",
        )

        # print("RESULT TYPE:", type(result))
        # print("RESULT:", repr(result)[:2000])

        # print("RESULT DATA TYPE:", type(result.data))
        # print("RESULT DATA:", repr(result.data)[:3000])

        if result.status != "ok":
            raise RuntimeError(
                result.error or "Google Hotels search failed"
            )

        # Extract raw HasData response.
        properties = extract_hotel_properties(result.data)
        print("EXTRACTED HOTEL COUNT:", len(properties))

        if properties:
            print("FIRST HOTEL:", properties[0].get("name"))
            print("FIRST HOTEL PRICE:", properties[0].get("totalRate"))

        # Filter and retain only five hotels.
        hotel_options = compact_hotel_results(
            properties,
            limit=8,
        )

        # Convert to readable Markdown.
        hotel_markdown = format_hotel_markdown(
            hotel_options,
            check_in,
            check_out,
        )

        return {
            "hotel_results": hotel_markdown,
            "hotel_options": hotel_options,
            "messages": [
                AIMessage(content="Hotel search completed.")
            ],
        }

    except Exception as exc:
        print(f"Hotel search error: {exc}")

        return {
            "hotel_results": "Hotel search is currently unavailable.",
            "hotel_options": [],
            "messages": [
                AIMessage(content="Hotel search failed.")
            ],
        }
    

# ============================================================
# WEATHER AGENT
# ============================================================
@traceable(name="Weather Agent", run_type="chain")
async def weather_agent(state: TravelState):

    city = _get_weather_city(state)

    print("\n========== WEATHER AGENT INPUT ==========")
    print("User query:", state.get("user_query"))
    print("Extracted city:", city)
    print("=========================================\n")

    if not city:
        result = "Please specify a city for the weather search."

        return {
            "weather_results": result,
            "messages": [AIMessage(content=result)],
        }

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

    result = result = _format_weather_response(
        weather_data,
        forecast_data,
    )

    return {
        "weather_results": result,
        "messages": [
            AIMessage(content="Weather agent completed.")
        ],
    }

# ============================================================
# OPTION RECOMMENDATION AND USER SELECTION
# ============================================================

def option_recommendation_node(state: TravelState):
    """Rank fetched candidates and prepare suggestions without auto-selecting."""
    flight_options = state.get("flight_options") or []
    hotel_options = state.get("hotel_options") or []

    round_trip = [
        item for item in flight_options
        if item.get("direction") == "round_trip" and item.get("selectable", True)
    ]
    outbound = [
        item for item in flight_options
        if item.get("direction") == "outbound" and item.get("selectable", True)
    ]
    returning = [
        item for item in flight_options
        if item.get("direction") == "return" and item.get("selectable", True)
    ]
    priced_hotels = [item for item in hotel_options if item.get("total_price") is not None]
    recommendable_hotels = priced_hotels or [
        item for item in hotel_options if item.get("rating") is not None
    ]
    selectable_hotels = [
        item for item in hotel_options
        if item.get("name") and item.get("name") != "Unknown hotel"
    ]

    def has_scoring_data(option):
        return any(value is not None for value in (option.get("score_breakdown") or {}).values())

    recommended_flight = round_trip[0] if round_trip and has_scoring_data(round_trip[0]) else None
    recommended_outbound = outbound[0] if outbound and has_scoring_data(outbound[0]) else None
    recommended_return = returning[0] if returning and has_scoring_data(returning[0]) else None
    recommended_hotel = recommendable_hotels[0] if recommendable_hotels else None

    budget = (state.get("trip_constraints") or {}).get("budget")
    budget_flights = round_trip
    one_way_pairs = []
    if not round_trip and outbound and returning:
        one_way_pairs = pair_one_way_flights(outbound, returning)
        budget_flights = one_way_pairs

    combinations = budget_candidate_combinations(
        budget_flights,
        priced_hotels,
        budget,
        flexibility=state.get("budget_flexibility", 0.15),
    )

    # If a same-currency flight + hotel combination fits the flexible budget,
    # recommend that combination rather than two individually strong options.
    if combinations:
        best = combinations[0]
        hotel_by_id = {item.get("id"): item for item in selectable_hotels}
        recommended_hotel = hotel_by_id.get(best.get("hotel_id"), recommended_hotel)

        if best.get("outbound_flight_id") and best.get("return_flight_id"):
            outbound_by_id = {item.get("id"): item for item in outbound}
            return_by_id = {item.get("id"): item for item in returning}
            recommended_outbound = outbound_by_id.get(
                best.get("outbound_flight_id"), recommended_outbound
            )
            recommended_return = return_by_id.get(
                best.get("return_flight_id"), recommended_return
            )
        else:
            flight_by_id = {item.get("id"): item for item in round_trip}
            recommended_flight = flight_by_id.get(
                best.get("flight_id"), recommended_flight
            )

    requires_selection = bool(
        "itinerary_agent" in (state.get("selected_agents") or [])
        and (round_trip or outbound or returning or selectable_hotels)
    )

    return {
        "flight_options": flight_options,
        "hotel_options": hotel_options,
        "recommended_flight": recommended_flight,
        "recommended_outbound_flight": recommended_outbound,
        "recommended_return_flight": recommended_return,
        "recommended_hotel": recommended_hotel,
        "budget_candidate_combinations": combinations,
        "recommendation_notes": {
            "budget": (
                f"At least one flight + hotel combination is within the stated budget "
                f"or its {round(float(state.get('budget_flexibility', 0.15)) * 100)}% flexibility."
                if combinations
                else (
                    "No comparable flight + hotel subtotal could be confirmed within "
                    "the flexible budget. Some prices may be missing, currencies may "
                    "differ, or every comparable combination may exceed the limit. "
                    "Review the individual prices before confirming."
                    if budget else
                    "No overall budget was provided, so combinations are not budget-filtered."
                )
            ),
            "flight": (
                "Ranked using only returned price, duration and stop information. "
                "No preferred airline or departure time was assumed."
                if recommended_flight or recommended_outbound or recommended_return
                else "No structured flight candidate was available to score."
            ),
            "hotel": (
                "Ranked using returned total price, guest rating and review count. "
                "Unpriced hotels remain visible but are not preferred over priced options."
                if recommended_hotel
                else "No sufficiently detailed hotel candidate was available to score."
            ),
        },
        "options_selection_required": requires_selection,
    }


def human_option_selection_agent(state: TravelState):
    """Pause for explicit user choice; validate IDs against fetched candidates."""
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

    flight_options = state.get("flight_options") or []
    hotel_options = state.get("hotel_options") or []
    flight_by_id = {item.get("id"): item for item in flight_options}
    hotel_by_id = {item.get("id"): item for item in hotel_options}

    round_trip = [
        item for item in flight_options
        if item.get("direction") == "round_trip" and item.get("selectable", True)
    ]
    outbound = [
        item for item in flight_options
        if item.get("direction") == "outbound" and item.get("selectable", True)
    ]
    returning = [
        item for item in flight_options
        if item.get("direction") == "return" and item.get("selectable", True)
    ]

    selected_flight = None
    selected_outbound = None
    selected_return = None

    if round_trip:
        flight_id = (
            selection.get("flight_id")
            or (state.get("recommended_flight") or {}).get("id")
            or round_trip[0].get("id")
        )
        selected_flight = flight_by_id.get(flight_id)
        if selected_flight is None:
            raise ValueError("Selected flight is not part of the fetched flight options.")
    else:
        if outbound:
            outbound_id = (
                selection.get("outbound_flight_id")
                or (state.get("recommended_outbound_flight") or {}).get("id")
                or outbound[0].get("id")
            )
            selected_outbound = flight_by_id.get(outbound_id)
            if selected_outbound is None:
                raise ValueError("Selected outbound flight is not part of the fetched options.")
        if returning:
            return_id = (
                selection.get("return_flight_id")
                or (state.get("recommended_return_flight") or {}).get("id")
                or returning[0].get("id")
            )
            selected_return = flight_by_id.get(return_id)
            if selected_return is None:
                raise ValueError("Selected return flight is not part of the fetched options.")

    selected_hotel = None
    if hotel_options:
        hotel_id = (
            selection.get("hotel_id")
            or (state.get("recommended_hotel") or {}).get("id")
            or hotel_options[0].get("id")
        )
        selected_hotel = hotel_by_id.get(hotel_id)
        if selected_hotel is None:
            raise ValueError("Selected hotel is not part of the fetched hotel options.")

    return {
        "selected_flight": selected_flight,
        "selected_outbound_flight": selected_outbound,
        "selected_return_flight": selected_return,
        "selected_hotel": selected_hotel,
        "flight_selection_status": "selected" if (selected_flight or selected_outbound or selected_return) else "not_available",
        "hotel_selection_status": "selected" if selected_hotel else "not_available",
        "options_selection_required": False,
        "messages": [AIMessage(content="User selected flight and hotel options.")],
    }


# ============================================================
# BUDGET AGENT
# ============================================================
@traceable(name="Budget Agent", run_type="chain")
def budget_agent(state: TravelState):

    print("\n========== BUDGET AGENT INPUT ==========")
    print("Trip Constraints:")
    print(state.get("trip_constraints"))

    print("\nFlight Results:")
    print(state.get("flight_results"))

    # print("\nHotel Results:")
    # print(state.get("hotel_results"))

    print("\nWeather Results:")
    print(state.get("weather_results"))
    print("=========================================\n")

    selected_flights = {
        "round_trip": state.get("selected_flight"),
        "outbound": state.get("selected_outbound_flight"),
        "return": state.get("selected_return_flight"),
    }
    selected_flights = {key: value for key, value in selected_flights.items() if value}
    selected_hotel = state.get("selected_hotel")

    flight_context = (
        json.dumps(selected_flights, ensure_ascii=False)
        if selected_flights
        else state.get("flight_results", "")
    )
    hotel_context = (
        json.dumps([selected_hotel], ensure_ascii=False)
        if selected_hotel
        else json.dumps(state.get("hotel_options", []), ensure_ascii=False)
    )
    budget_prompt = get_prompt(
        budget,
        user_query=state["user_query"],
        trip_constraints=state.get("trip_constraints", {}),
        flight_results=flight_context,
        hotel_context=hotel_context,
        weather_results=state.get("weather_results", ""),
        budget_flexibility=round(
            float(state.get("budget_flexibility", 0.15)) * 100
        ),
        budget_candidate_combinations=json.dumps(
            state.get("budget_candidate_combinations", []),
            ensure_ascii=False,
        ),
    )

    result = _llm_text(
        "You are a practical travel budget analyst. Analyze overall trip affordability only; do not create an itinerary or independently plan flights/hotels.",
        budget_prompt,
    )

    print("\n========== BUDGET AGENT OUTPUT ==========")
    print(result)
    print("=========================================\n")

    return {
        "budget_results": result,
        "messages": [
            AIMessage(content="Budget agent completed.")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# ============================================================
# ITINERARY AGENT
# ============================================================

@traceable(name="Itinerary Agent", run_type="chain")
def itinerary_agent(state: TravelState):

    print("\n========== ITINERARY AGENT INPUT ==========")

    print("Trip Constraints:")
    print(state.get("trip_constraints"))

    print("\nFlight Results:")
    print(state.get("flight_results"))

    # print("\nHotel Results:")
    # print(state.get("hotel_results"))

    print("\nWeather Results:")
    print(state.get("weather_results"))

    print("\nBudget Results:")
    print(state.get("budget_results"))
    selected_flights = {
        "round_trip": state.get("selected_flight"),
        "outbound": state.get("selected_outbound_flight"),
        "return": state.get("selected_return_flight"),
    }
    selected_flights = {key: value for key, value in selected_flights.items() if value}
    selected_hotel = state.get("selected_hotel")
    print("Selected flight(s):", selected_flights)
    print("Selected hotel:", selected_hotel)
    print("===========================================\n")

    itinerary_prompt = get_prompt(
        itinerary,
        user_query=state["user_query"],
        trip_constraints=state.get("trip_constraints", {}),
        flight_results=state.get("flight_results", ""),
        selected_flights=selected_flights,
        selected_hotels=[selected_hotel] if selected_hotel else [],
        weather_results=state.get("weather_results", ""),
        budget_results=state.get("budget_results", ""),
    )

    result = _llm_text(
        "You are an expert itinerary planner. This agent is only used for explicit trip-planning requests.",
        itinerary_prompt,
    )

    print("\n========== ITINERARY OUTPUT ==========")
    print(result)
    print("======================================\n")

    approval_request = f"""
Please review this draft travel plan.

{result}

Reply with approval or feedback.
"""

    return {
        "itinerary": result,
        "approval_request": approval_request,
        "messages": [
            AIMessage(
                content="Draft itinerary created for human review."
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# ============================================================
# HUMAN APPROVAL AGENT
# ============================================================

@traceable(name="Human Approval Agent", run_type="chain")
def human_approval_agent(state: TravelState):

    feedback = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get(
                "itinerary",
                "",
            ),
            "approval_request": state.get(
                "approval_request",
                "",
            ),
            "expected_response": {
                "approved": True,
                "feedback": "Optional feedback for revision",
            },
        }
    )

    feedback = feedback if isinstance(feedback, dict) else {}
    approved = bool(feedback.get("approved", False))
    human_feedback = str(feedback.get("feedback", ""))

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [
            AIMessage(
                content="Human approval step completed."
            )
        ],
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
        final_response_agent=get_prompt(final_response_approved, itinerary=state.get('itinerary', ''), budget_results=state.get('budget_results', ''))

    else:
        final_response_agent=get_prompt(final_response_rejected, user_query=state.get('user_query', ''), itinerary=state.get('itinerary', ''), human_feedback=state.get('human_feedback', ''), budget_results=state.get('budget_results', ''))
         
    result = _llm_text(
        "You produce final user-ready travel plans.",
        final_response_agent,
    )

    print("\n========== FINAL RESPONSE ==========")
    print(result)
    print("====================================\n")

    return {
        "final_response": result,
        "messages": [
            AIMessage(content=result)
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }