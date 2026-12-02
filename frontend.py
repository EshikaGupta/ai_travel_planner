import os
import re
import uuid
from datetime import datetime

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from graph import app


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Travel Booking System",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SESSION STATE
# ============================================================

def format_itinerary_markdown(content) -> str:
    """Repair common malformed itinerary tables before passing them to Streamlit."""
    if content is None:
        return ""
    text = str(content).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""

    # Convert inline pipe-separated schedule segments into separate Markdown rows.
    time_range = r"\d{1,2}:\d{2}\s*[–—-]\s*\d{1,2}:\d{2}"
    inline_pattern = re.compile(
        rf"(?:\s*\|{{1,2}}\s*)?({time_range})\s*\|+\s*(.*?)"
        rf"(?=(?:\s*\|{{1,2}}\s*{time_range}\s*\|+)|$)",
        re.IGNORECASE,
    )

    repaired_lines = []
    for line in text.split("\n"):
        matches = list(inline_pattern.finditer(line))
        # Only rewrite when the line contains at least two recognizable timed items.
        if len(matches) >= 2:
            prefix = line[:matches[0].start()].strip(" |")
            if prefix:
                repaired_lines.append(prefix)
            repaired_lines.extend(
                f"| {m.group(1).strip()} | {m.group(2).strip().strip('| ')} |"
                for m in matches
            )
        else:
            repaired_lines.append(line)

    # Normalize existing Markdown table rows: trim empty trailing cells and
    # fold any unexpected extra cells into the Activity column.
    output = []
    in_table = False
    for line in repaired_lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 3:
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            while len(cells) > 2 and not cells[-1]:
                cells.pop()
            if cells and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells):
                output.append("| --- | --- |")
                in_table = True
                continue
            if len(cells) > 2:
                cells = [cells[0], " — ".join(cell for cell in cells[1:] if cell)]
            if len(cells) == 1:
                cells.append("")
            output.append(f"| {cells[0]} | {cells[1]} |")
            in_table = True
        else:
            output.append(line)
            if stripped:
                in_table = False

    return "\n".join(output)


def init_state():
    defaults = {
        "user_id": "demo_user",
        "thread_id": None,
        "llm_provider": "gemini",
        "latest_result": None,
        "waiting_for_approval": False,
        "waiting_for_selection": False,
        "history": [],
        "active_history_index": None,
        "query_text": "",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if not st.session_state.thread_id:
        st.session_state.thread_id = new_thread_id(st.session_state.user_id)


def new_thread_id(user_id: str) -> str:
    safe_user = (user_id or "user").strip().replace(" ", "_")
    return f"{safe_user}_{uuid.uuid4().hex[:8]}"


def get_interrupt_payload(result):
    interrupts = result.get("__interrupt__", []) if isinstance(result, dict) else []
    if not interrupts:
        return {}
    item = interrupts[0]
    value = getattr(item, "value", None)
    if value is None and isinstance(item, dict):
        value = item.get("value", item)
    return value if isinstance(value, dict) else {}


def _display_value(value, fallback="Not provided"):
    return str(value).strip() if value not in (None, "") else fallback


def format_flight_option(option):
    airline = _display_value(option.get("airline"), "Airline not provided")
    departure = _display_value(option.get("departure"), "Departure unavailable")
    arrival = _display_value(option.get("arrival"), "Arrival unavailable")

    duration = option.get("duration")
    if duration is None:
        duration_text = "Duration unavailable"
    else:
        hours, minutes = divmod(int(round(duration)), 60)
        duration_text = f"{hours}h {minutes}m" if hours else f"{minutes}m"

    stops = option.get("stops")
    stops_text = "Non-stop" if stops == 0 else (
        f"{int(stops)} stop(s)" if stops is not None else "Stops unavailable"
    )

    price = option.get("price")
    currency = option.get("currency")
    if price is None:
        price_text = "Price unavailable"
    elif currency:
        price_text = f"{currency} {price:,.0f}"
    else:
        price_text = f"{price:,.0f} · currency not supplied"

    route = ""
    if option.get("origin") and option.get("destination"):
        route = f"{option['origin']} → {option['destination']}"

    parts = [airline]
    if route:
        parts.append(route)
    parts.append(f"{departure} → {arrival}")
    parts.append(f"{duration_text} · {stops_text}")
    parts.append(price_text)
    return "  |  ".join(parts)


def format_hotel_option(option):
    name = _display_value(option.get("name"), "Hotel name unavailable")
    rating = option.get("rating")
    rating_text = f"★ {rating}/5" if rating is not None else "Rating unavailable"
    reviews = option.get("reviews")
    reviews_text = f"{int(reviews):,} reviews" if reviews is not None else "Review count unavailable"
    hotel_class = option.get("hotel_class")
    class_text = f"{hotel_class}-star" if hotel_class is not None else "Category unavailable"
    price = option.get("total_price")
    price_text = f"₹{price:,.0f} total" if price is not None else "Price unavailable"
    location = _display_value(option.get("location"), "Location not provided")
    amenities = ", ".join(option.get("amenities") or [])
    if len(amenities) > 115:
        amenities = amenities[:112].rsplit(", ", 1)[0] + "…"
    amenities = amenities or "Amenities not provided"

    return (
        f"{name}  |  {rating_text} · {reviews_text}  |  {class_text}  |  "
        f"{price_text}  |  {location}  |  {amenities}"
    )


def _money(value, currency=None):
    if value is None:
        return "Price unavailable"
    return f"{currency} {value:,.0f}" if currency else f"{value:,.0f} (currency not supplied)"


def render_flight_cards(options, recommended, selection_key, label):
    """Render each flight as a readable selectable card."""
    if selection_key not in st.session_state:
        st.session_state[selection_key] = recommended or (options[0]["id"] if options else None)

    for index, option in enumerate(options, start=1):
        option_id = option["id"]
        selected = st.session_state[selection_key] == option_id
        is_recommended = bool(recommended and option_id == recommended)

        with st.container(border=True):
            top = st.columns([5, 1.25, 1.25])
            with top[0]:
                prefix = "⭐ RECOMMENDED · " if is_recommended else ""
                st.markdown(f"**{prefix}{option.get('airline') or 'Airline not provided'}**")
                route = f"{option.get('origin') or '—'} → {option.get('destination') or '—'}"
                st.caption(route)
            with top[1]:
                st.markdown(f"**{_money(option.get('price'), option.get('currency'))}**")
                st.caption("Flight price")
            with top[2]:
                st.markdown("**✓ Selected**" if selected else "**Available**")
                st.caption("Your choice" if selected else f"Option {index}")

            st.divider()
            details = st.columns(4)
            with details[0]:
                st.markdown("**DEPARTURE**")
                st.write(_display_value(option.get("departure"), "—"))
            with details[1]:
                st.markdown("**ARRIVAL**")
                st.write(_display_value(option.get("arrival"), "—"))
            with details[2]:
                duration = option.get("duration")
                if duration is None:
                    duration_label = "—"
                else:
                    h, m = divmod(int(round(duration)), 60)
                    duration_label = f"{h}h {m}m"
                st.markdown("**DURATION**")
                st.write(duration_label)
            with details[3]:
                stops = option.get("stops")
                stops_label = "Non-stop" if stops == 0 else (
                    f"{stops} stop(s)" if stops is not None else "—"
                )
                st.markdown("**STOPS**")
                st.write(stops_label)

            button_label = "✓ Selected" if selected else f"Choose {label.lower()}"
            if st.button(
                button_label,
                key=f"{selection_key}_button_{option_id}",
                type="primary" if selected else "secondary",
                use_container_width=True,
            ):
                st.session_state[selection_key] = option_id
                st.rerun()


def render_hotel_cards(options, recommended, selection_key):
    """Render each hotel as a readable selectable card."""
    if selection_key not in st.session_state:
        st.session_state[selection_key] = recommended or (options[0]["id"] if options else None)

    for index, option in enumerate(options, start=1):
        option_id = option["id"]
        selected = st.session_state[selection_key] == option_id
        is_recommended = bool(recommended and option_id == recommended)

        with st.container(border=True):
            top = st.columns([5, 1.5, 1.2])
            with top[0]:
                prefix = "⭐ RECOMMENDED · " if is_recommended else ""
                st.markdown(f"**{prefix}{option.get('name') or 'Hotel name unavailable'}**")
                rating = option.get("rating")
                reviews = option.get("reviews")
                rating_text = f"★ {rating}/5" if rating is not None else "Rating unavailable"
                if reviews is not None:
                    rating_text += f" · {int(reviews):,} reviews"
                st.caption(rating_text)
            with top[1]:
                st.markdown(f"**{_money(option.get('total_price'), '₹')}**")
                st.caption("Total stay price")
            with top[2]:
                st.markdown("**✓ Selected**" if selected else f"**Option {index}**")

            st.divider()
            details = st.columns(3)
            with details[0]:
                st.markdown("**CATEGORY**")
                st.write(f"{option.get('hotel_class')}-star" if option.get("hotel_class") is not None else "Not provided")
            with details[1]:
                st.markdown("**LOCATION**")
                st.write(_display_value(option.get("location"), "Not provided"))
            with details[2]:
                st.markdown("**AMENITIES**")
                amenities = option.get("amenities") or []
                st.write(", ".join(amenities[:4]) if amenities else "Not provided")

            button_label = "✓ Selected" if selected else "Choose hotel"
            if st.button(
                button_label,
                key=f"{selection_key}_button_{option_id}",
                type="primary" if selected else "secondary",
                use_container_width=True,
            ):
                st.session_state[selection_key] = option_id
                st.rerun()


init_state()


# ============================================================
# QUICK PACKAGES
# ============================================================

PACKAGES = [
    {
        "name": "Dubai Weekend",
        "short": "🇦🇪 Dubai",
        "query": "Plan a 3-day Dubai weekend trip including flights, hotels and sightseeing.",
        "image": "https://images.unsplash.com/photo-1512453979798-5ea266f8880c?w=700&q=80",
    },
    {
        "name": "Japan Explorer",
        "short": "🇯🇵 Japan",
        "query": "Plan a 7-day Japan trip including flights, hotels and sightseeing under INR 2 lakh.",
        "image": "https://images.unsplash.com/photo-1540959733332-eab4deabeeaf?w=700&q=80",
    },
    {
        "name": "Paris Escape",
        "short": "🇫🇷 Paris",
        "query": "Plan a 5-day Paris trip including flights, hotels and major attractions.",
        "image": "https://images.unsplash.com/photo-1502602898657-3e91760cbb34?w=700&q=80",
    },
    {
        "name": "Bali Backpacking",
        "short": "🇮🇩 Bali",
        "query": "Plan a 10-day budget backpacking trip to Bali with affordable stays and activities.",
        "image": "https://images.unsplash.com/photo-1537996194471-e657df975ab4?w=700&q=80",
    },
    {
        "name": "Rome Getaway",
        "short": "🇮🇹 Rome",
        "query": "Plan a 5-day Rome trip including flights, hotels, sightseeing and food experiences.",
        "image": "https://images.unsplash.com/photo-1552832230-c0197dd311b5?w=700&q=80",
    },
]


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #070b12; }
[data-testid="stHeader"], [data-testid="stToolbar"] { display: block !important; visibility: visible !important; opacity: 1 !important; background: transparent !important; }
button[data-testid="stSidebarCollapseButton"], button[data-testid="stSidebarCollapsedControl"] { display:flex !important; visibility:visible !important; opacity:1 !important; z-index:1000000 !important; }
#MainMenu, footer { display:none !important; }
section[data-testid="stSidebar"] { min-width:290px !important; max-width:290px !important; background:#080d17 !important; border-right:1px solid #182337; }
.block-container { max-width:1250px; padding-top:1.2rem; padding-bottom:3rem; }
.sidebar-brand { font-size:.95rem; font-weight:700; color:#eaf4ff; margin-bottom:1.3rem; }
.sidebar-muted, .section-label { color:#72b3f7; font-size:.72rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; margin:1.3rem 0 .5rem; }
.sidebar-muted { color:#6f89a5; margin:1rem 0 .45rem; }
.sidebar-tech { background:#0d1625; border:1px solid #172942; border-radius:8px; padding:.48rem .7rem; color:#9bb6d1; font-size:.78rem; margin-bottom:.35rem; }
.history-empty { color:#526b84; font-size:.78rem; line-height:1.5; }
section[data-testid="stSidebar"] .stButton > button { width:100%; text-align:left; background:#0d1625; color:#a9bfd6; border:1px solid #172942; border-radius:8px; font-size:.78rem; padding:.48rem .65rem; }
.hero { height:250px; border-radius:16px; overflow:hidden; position:relative; margin-bottom:1.3rem; border:1px solid #1b2b42; background:linear-gradient(90deg, rgba(4,9,17,.94), rgba(4,9,17,.58), rgba(4,9,17,.78)), url('https://images.unsplash.com/photo-1436491865332-7a61a109cc05?w=1600&q=85') center/cover; }
.hero-inner { position:absolute; inset:0; display:flex; flex-direction:column; justify-content:center; padding:2.4rem; }
.hero-badge { display:inline-block; width:fit-content; background:rgba(20,105,205,.2); border:1px solid rgba(69,157,255,.45); color:#77b8ff; padding:.3rem .75rem; border-radius:999px; font-size:.67rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.7rem; }
.hero-title { color:white; font-size:2.45rem; line-height:1.1; font-weight:800; margin-bottom:.55rem; }
.hero-subtitle { color:#a4bad1; max-width:680px; font-size:.92rem; line-height:1.6; }
.package-card { height:105px; border-radius:10px; overflow:hidden; position:relative; border:1px solid #20334c; background-size:cover; background-position:center; }
.package-card:after { content:""; position:absolute; inset:0; background:linear-gradient(transparent 25%, rgba(3,7,14,.88)); }
.package-title { position:absolute; z-index:2; left:.75rem; bottom:.55rem; color:white; font-size:.8rem; font-weight:700; }
div[data-testid="stTextArea"] textarea { background:#09121f !important; color:#e8f4ff !important; border:1px solid #27405e !important; border-radius:10px !important; font-size:.92rem !important; }
div[data-testid="stButton"] > button[kind="primary"] { min-height:48px; border:0 !important; border-radius:10px !important; background:linear-gradient(135deg,#0878e8,#0756ad) !important; color:white !important; font-weight:700 !important; }
.stMarkdown, .stMarkdown p, .stMarkdown span, .stMarkdown li, .stMarkdown strong, .stMarkdown em { color:#fff !important; }
.stMarkdown table th, .stMarkdown table td { color:#fff !important; border-color:#26384d !important; }

/* High-contrast option cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #0d1726 !important;
    border: 1px solid #29415e !important;
    border-radius: 13px !important;
    padding: .25rem !important;
    margin: .55rem 0 !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] strong {
    color: #f1f6ff !important;
    font-size: .94rem !important;
    line-height: 1.55 !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stCaptionContainer"] p {
    color: #a9bfd8 !important;
    font-size: .82rem !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] strong {
    color: #8fc8ff !important;
    font-size: .72rem !important;
    letter-spacing: .045em !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] hr {
    border-color: #29415e !important;
    margin: .45rem 0 !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] button {
    min-height: 38px !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
}

.agent-pill { display:inline-block; padding:.3rem .65rem; border-radius:999px; background:#0d2035; border:1px solid #1d4368; color:#83bcf0; font-size:.72rem; margin-right:.3rem; margin-bottom:.3rem; }
.metric-card { background:#0b1421; border:1px solid #1b304a; border-radius:10px; padding:.75rem; text-align:center; }
.metric-number { color:#54aaff; font-size:1.35rem; font-weight:800; }
.metric-label { color:#67829e; font-size:.66rem; text-transform:uppercase; letter-spacing:.07em; }
hr { border-color:#17283d !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('<div class="sidebar-brand">🌐 AI Travel Planner</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-muted">Session</div>', unsafe_allow_html=True)

    user_id = st.text_input(
        "User ID",
        value=st.session_state.user_id,
        label_visibility="collapsed",
        key="sidebar_user_id",
    )

    if user_id != st.session_state.user_id:
        st.session_state.user_id = user_id
        st.session_state.thread_id = new_thread_id(user_id)

    if st.button("＋ New conversation"):
        st.session_state.thread_id = new_thread_id(st.session_state.user_id)
        st.session_state.latest_result = None
        st.session_state.waiting_for_approval = False
        st.session_state.waiting_for_selection = False
        st.session_state.query_text = ""
        st.session_state.active_history_index = None
        st.rerun()
    st.markdown('<div class="sidebar-muted">LLM</div>', unsafe_allow_html=True)
    st.session_state.llm_provider = st.selectbox("Select LLM", ["gemini", "groq"], index=["gemini", "groq"].index(st.session_state.llm_provider), label_visibility="collapsed")
    from config import set_provider

    set_provider(st.session_state.llm_provider)

    st.markdown('<div class="sidebar-muted">Powered by</div>', unsafe_allow_html=True)
    for item in ["🔗 LangGraph", "🧠 Gemini / Groq", "🐘 PostgreSQL", "🔎 Google Hotels API", "✈️ Google Flights API"]:
        st.markdown(f'<div class="sidebar-tech">{item}</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-muted">Recent trips</div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.markdown('<div class="history-empty">Your generated travel requests will appear here.</div>', unsafe_allow_html=True)
    else:
        for index, item in enumerate(reversed(st.session_state.history[-12:])):
            original_index = len(st.session_state.history) - 1 - index
            title = item["query"].strip().replace("\n", " ")
            if len(title) > 34:
                title = title[:34] + "…"
            if st.button(f"🗺️ {title}", key=f"history_{original_index}", help=item["query"]):
                st.session_state.query_text = item["query"]
                st.session_state.latest_result = item.get("result")
                st.session_state.waiting_for_approval = item.get("waiting_for_approval", False)
                st.session_state.waiting_for_selection = item.get("waiting_for_selection", False)
                st.session_state.thread_id = item.get("thread_id", st.session_state.thread_id)
                st.session_state.active_history_index = original_index
                st.rerun()


st.markdown("""
<div class="hero"><div class="hero-inner">
<div class="hero-badge">✦ Multi-Agent AI System</div>
<div class="hero-title">✈️ AI Travel Booking System</div>
<div class="hero-subtitle">Your AI travel team for flights, hotels, weather, budgets and complete trip planning — with each specialist agent running only when your request needs it.</div>
</div></div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-label">✦ Explore ready-made trips</div>', unsafe_allow_html=True)

package_cols = st.columns(len(PACKAGES))
for col, package in zip(package_cols, PACKAGES):
    with col:
        st.markdown(f"<div class='package-card' style=\"background-image:url('{package['image']}')\"><div class='package-title'>{package['short']}</div></div>", unsafe_allow_html=True)
quick_cols = st.columns(len(PACKAGES))
for col, package in zip(quick_cols, PACKAGES):
    with col:
        if st.button(package["name"], key=f"package_{package['name']}", use_container_width=True):
            st.session_state.query_text = package["query"]
            st.rerun()


# ============================================================
# QUERY INPUT
# ============================================================

st.markdown('<div class="section-label">🗺️ Describe your request</div>', unsafe_allow_html=True)

query = st.text_area(
    "Travel request",
    placeholder="e.g. Plan a 7-day Japan trip including flights, hotels and sightseeing under INR 2 lakh",
    height=95,
    label_visibility="collapsed",
    key="query_text",
)
budget_flexibility_percent = st.slider(
    "Budget flexibility",
    min_value=10,
    max_value=20,
    value=15,
    step=5,
    help="Allows the AI to consider flight + hotel subtotals up to this percentage above your budget. This is not an instruction to spend more.",
)
st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

streamed_agents = set()

if st.button("🚀 Generate My Travel Plan", type="primary", use_container_width=True):
    if not query.strip():
        st.warning("Please enter a travel request first.")
    else:
        st.session_state.latest_result = None
        st.session_state.waiting_for_approval = False
        st.session_state.waiting_for_selection = False
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        input_state = {
            "messages": [HumanMessage(content=query)],
            "user_id": st.session_state.user_id,
            "user_query": query,
            "flight_results": "",
            "flight_options": [],
            "hotel_results": "",
            "hotel_options": [],
            "weather_results": "",
            "budget_results": "",
            "budget_flexibility": budget_flexibility_percent / 100.0,
            "itinerary": "",
            "final_response": "",
            "llm_calls": 0,
        }
        with st.status("🤖 Running the travel agents...", expanded=True) as status:
            try:
                result = None
                for mode, chunk in app.stream(input_state, config=config, stream_mode=["custom", "values"]):
                    if mode == "custom" and isinstance(chunk, dict) and chunk.get("type") == "agent_result":
                        agent, content = chunk.get("agent", ""), chunk.get("content", "")
                        titles = {
                            "flight_agent": "✈️ Flight Information",
                            "hotel_agent": "🏨 Hotel Information",
                            "weather_agent": "🌤️ Weather Information",
                            "budget_agent": "💰 Budget Analysis",
                            "itinerary_agent": "🗓️ Draft Itinerary",
                        }
                        if content:
                            title = titles.get(agent, agent.replace("_", " ").title())
                            # Flight and hotel results are rendered as selectable controls
                            # after the graph reaches its option-selection interrupt.
                            if agent not in ("flight_agent", "hotel_agent"):
                                streamed_agents.add(agent)
                                with st.expander(title, expanded=True):
                                    st.markdown(format_itinerary_markdown(content) if agent == "itinerary_agent" else str(content))
                            status.update(label=f"✅ {title} completed", state="running", expanded=True)
                    elif mode == "values" and isinstance(chunk, dict):
                        result = chunk

                payload = get_interrupt_payload(result or {})
                selection_pause = payload.get("kind") == "option_selection"
                approval_pause = bool(result and "__interrupt__" in result and not selection_pause)
                status.update(
                    label="⏸️ Choose your flight and hotel" if selection_pause else "⏸️ Waiting for itinerary approval" if approval_pause else "✅ Request completed",
                    state="complete",
                    expanded=False,
                )

            except Exception as exc:
                status.update(label="❌ Request failed", state="error", expanded=True)
                st.exception(exc)
                result = None

        if result is not None:
            payload = get_interrupt_payload(result)
            waiting_selection = payload.get("kind") == "option_selection"
            waiting_approval = bool("__interrupt__" in result and not waiting_selection)
            st.session_state.latest_result = result
            st.session_state.waiting_for_selection = waiting_selection
            st.session_state.waiting_for_approval = waiting_approval
            st.session_state.history.append({
                "query": query,
                "result": result,
                "thread_id": st.session_state.thread_id,
                "waiting_for_approval": waiting_approval,
                "waiting_for_selection": waiting_selection,
                "created_at": datetime.now().strftime("%d %b %Y, %H:%M"),
            })


# ============================================================
# RESULTS
# ============================================================

result = st.session_state.get("latest_result")

if result:
    selected_agents = result.get("selected_agents", [])

    st.markdown("---")
    st.markdown('<div class="section-label">🤖 Agent pipeline</div>', unsafe_allow_html=True)

    if selected_agents:
        pills = "".join(f'<span class="agent-pill">{agent.replace("_", " ").title()}</span>' for agent in selected_agents)
        st.markdown(pills, unsafe_allow_html=True)
    else:
        st.caption("No specialist agents selected.")

    reasoning = result.get("supervisor_reasoning", "")
    if reasoning:
        with st.expander("Supervisor decision", expanded=False):
            st.write(reasoning)

    # Render flight and hotel choices inline where their information belongs.
    # During the selection pause, the raw text lists are replaced by real radio controls.
    waiting_selection = st.session_state.get("waiting_for_selection", False)
    flight_options = [x for x in (result.get("flight_options") or []) if x.get("selectable", True)]
    hotel_options = result.get("hotel_options") or []
    rec_flight = result.get("recommended_flight") or {}
    rec_out = result.get("recommended_outbound_flight") or {}
    rec_ret = result.get("recommended_return_flight") or {}
    rec_hotel = result.get("recommended_hotel") or {}
    notes = result.get("recommendation_notes") or {}
    selection = {}

    st.markdown('<div class="section-label">✈️ Flights</div>', unsafe_allow_html=True)
    if waiting_selection and flight_options:
        for note_key, title in (("flight", "Flight recommendation"), ("budget", "Budget check")):
            if notes.get(note_key):
                st.caption(f"{title}: {notes[note_key]}")

        round_trip = [x for x in flight_options if x.get("direction") == "round_trip"]
        outbound = [x for x in flight_options if x.get("direction") == "outbound"]
        returning = [x for x in flight_options if x.get("direction") == "return"]
        if round_trip:
            render_flight_cards(
                round_trip,
                rec_flight.get("id"),
                "selected_round_trip_flight_id",
                "Flight",
            )
            selection["flight_id"] = st.session_state["selected_round_trip_flight_id"]
        else:
            if outbound:
                render_flight_cards(
                    outbound,
                    rec_out.get("id"),
                    "selected_outbound_flight_id",
                    "Outbound flight",
                )
                selection["outbound_flight_id"] = st.session_state["selected_outbound_flight_id"]
            if returning:
                render_flight_cards(
                    returning,
                    rec_ret.get("id"),
                    "selected_return_flight_id",
                    "Return flight",
                )
                selection["return_flight_id"] = st.session_state["selected_return_flight_id"]
    else:
        flight_text = result.get("flight_results", "")
        if flight_text and "flight_agent" not in streamed_agents:
            with st.expander("Available flight options", expanded=True):
                st.markdown(str(flight_text))
        elif not flight_text:
            st.caption("No flight information available.")

    st.markdown('<div class="section-label">🏨 Hotels</div>', unsafe_allow_html=True)
    if waiting_selection and hotel_options:
        if notes.get("hotel"):
            st.caption(f"Hotel recommendation: {notes['hotel']}")
        render_hotel_cards(
            hotel_options,
            rec_hotel.get("id"),
            "selected_hotel_id",
        )
        selection["hotel_id"] = st.session_state["selected_hotel_id"]
    else:
        hotel_text = result.get("hotel_results", "")
        if hotel_text and "hotel_agent" not in streamed_agents:
            with st.expander("Available hotels", expanded=True):
                st.markdown(str(hotel_text))
        elif not hotel_text:
            st.caption("No hotel information available.")

    # Other specialist results remain in their own sections.
    for agent, title, content in (
        ("weather_agent", "🌤️ Weather Information", result.get("weather_results", "")),
        ("budget_agent", "💰 Budget Analysis", result.get("budget_results", "")),
    ):
        if content and agent not in streamed_agents:
            st.markdown(f'<div class="section-label">{title.split()[0]}</div>', unsafe_allow_html=True)
            with st.expander(title, expanded=True):
                st.markdown(str(content))

    draft = result.get("itinerary", "")
    if "__interrupt__" in result:
        payload = get_interrupt_payload(result)
        if payload.get("kind") != "option_selection":
            draft = payload.get("draft_itinerary", draft)
    if draft and "itinerary_agent" not in streamed_agents:
        st.markdown('<div class="section-label">🗓️ Draft itinerary</div>', unsafe_allow_html=True)
        with st.expander("🗓️ Draft Itinerary", expanded=True):
            st.markdown(format_itinerary_markdown(draft))

    # The same controls above submit the user's choices to the graph.
    if waiting_selection:
        combinations = result.get("budget_candidate_combinations") or []
        if combinations:
            best = combinations[0]
            st.info(
                f"Top comparable flight + hotel subtotal: {best['currency']} {best['flight_hotel_subtotal']:,.0f} "
                f"({best['budget_status'].replace('_', ' ')}). This is not the complete trip cost."
            )

        if st.button("Confirm flight and hotel choices", type="primary", use_container_width=True):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            try:
                with st.spinner("Calculating your budget and creating the itinerary..."):
                    next_result = app.invoke(Command(resume=selection), config=config)
                payload = get_interrupt_payload(next_result)
                next_waiting_selection = payload.get("kind") == "option_selection"
                next_waiting_approval = bool("__interrupt__" in next_result and not next_waiting_selection)
                st.session_state.latest_result = next_result
                st.session_state.waiting_for_selection = next_waiting_selection
                st.session_state.waiting_for_approval = next_waiting_approval
                for item in reversed(st.session_state.history):
                    if item.get("thread_id") == st.session_state.thread_id:
                        item["result"] = next_result
                        item["waiting_for_selection"] = next_waiting_selection
                        item["waiting_for_approval"] = next_waiting_approval
                        break
                st.rerun()
            except Exception as exc:
                st.error(f"Could not resume option selection: {exc}")

    agents_run = len(selected_agents)
    llm_calls = result.get("llm_calls", 0)
    metrics = st.columns(3)
    with metrics[0]:
        st.markdown(f'<div class="metric-card"><div class="metric-number">{agents_run}</div><div class="metric-label">Agents selected</div></div>', unsafe_allow_html=True)
    with metrics[1]:
        st.markdown(f'<div class="metric-card"><div class="metric-number">{llm_calls}</div><div class="metric-label">LLM calls</div></div>', unsafe_allow_html=True)
    with metrics[2]:
        pending = st.session_state.waiting_for_approval or st.session_state.waiting_for_selection
        st.markdown(f'<div class="metric-card"><div class="metric-number">{"⏳" if pending else "✓"}</div><div class="metric-label">Status</div></div>', unsafe_allow_html=True)


# ============================================================
# HUMAN APPROVAL
# ============================================================

if st.session_state.get("waiting_for_approval"):
    st.markdown("---")
    st.markdown('<div class="section-label">👤 Human approval</div>', unsafe_allow_html=True)
    approved = st.radio("Approve this draft?", ["Yes", "No, revise it"], horizontal=True, key="approval_choice")
    feedback = st.text_area("Feedback", placeholder="Optional feedback for the itinerary agent...", disabled=approved == "Yes", key="approval_feedback")
    if st.button("Submit approval", type="primary", use_container_width=True):
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        try:
            with st.spinner("Preparing the final response..."):
                final_result = app.invoke(Command(resume={"approved": approved == "Yes", "feedback": feedback}), config=config)
            st.session_state.latest_result = final_result
            st.session_state.waiting_for_approval = False
            st.session_state.waiting_for_selection = False
            for item in reversed(st.session_state.history):
                if item.get("thread_id") == st.session_state.thread_id:
                    item["result"] = final_result
                    item["waiting_for_approval"] = False
                    item["waiting_for_selection"] = False
                    break
            st.rerun()
        except Exception as exc:
            st.error(f"Could not resume itinerary approval: {exc}")


# ============================================================
# FINAL RESPONSE
# ============================================================

final_result = st.session_state.get("latest_result")
if final_result and final_result.get("final_response"):
    st.markdown("---")
    st.markdown('<div class="section-label">✨ Final travel plan</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(format_itinerary_markdown(final_result["final_response"]))
    st.download_button("⬇️ Download response", data=final_result["final_response"], file_name="travel_plan.txt", mime="text/plain", use_container_width=True)
