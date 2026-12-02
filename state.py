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

    flight_results: str
    flight_options: list[dict[str, Any]]
    hotel_results: str
    hotel_options: list[dict[str, Any]]
    weather_results: str
    budget_results: str
    itinerary: str

    # Recommended options are not the same as user-confirmed selections.
    recommended_flight: dict[str, Any] | None
    recommended_outbound_flight: dict[str, Any] | None
    recommended_return_flight: dict[str, Any] | None
    recommended_hotel: dict[str, Any] | None
    selected_flight: dict[str, Any] | None
    selected_outbound_flight: dict[str, Any] | None
    selected_return_flight: dict[str, Any] | None
    selected_hotel: dict[str, Any] | None
    options_selection_required: bool
    recommendation_notes: dict[str, str]

    # 15% default, bounded in the frontend to 10-20%.
    budget_flexibility: float
    budget_candidate_combinations: list[dict[str, Any]]
    
    approval_request: str
    human_feedback: str
    approved: bool

    final_response: str
    llm_calls: int