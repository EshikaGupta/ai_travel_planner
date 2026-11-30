from typing import Annotated, Any, TypedDict
import operator

from langchain_core.messages import AnyMessage


class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_id: str
    user_query: str

    trip_constraints: dict[str, Any]
    selected_agents: list[str]
    supervisor_reasoning: str

    # Search results: human-readable summaries and structured candidates.
    flight_results: str
    flight_options: list[dict[str, Any]]
    hotel_results: str
    hotel_options: list[dict[str, Any]]
    weather_results: str

    # AI recommendations are deliberately separate from user selections.
    recommended_flight: dict[str, Any] | None
    recommended_outbound_flight: dict[str, Any] | None
    recommended_return_flight: dict[str, Any] | None
    recommended_hotel: dict[str, Any] | None
    selected_flight: dict[str, Any] | None
    selected_hotel: dict[str, Any] | None
    selected_outbound_flight: dict[str, Any] | None
    selected_return_flight: dict[str, Any] | None
    flight_selection_status: str
    hotel_selection_status: str
    options_selection_required: bool

    # A 15% default headroom is bounded to the agreed 10-20% range.
    budget_flexibility: float
    budget_candidate_combinations: list[dict[str, Any]]
    recommendation_notes: dict[str, str]
    budget_results: str
    budget_breakdown: dict[str, Any]
    itinerary: str

    approval_request: str
    human_feedback: str
    approved: bool

    final_response: str
    llm_calls: int
