"""AI Equipment Booking and Reservation Assistant.

Run with:
    streamlit run app.py
"""

from datetime import time as dt_time

import streamlit as st

from chatbot import llm, tools
from config import settings
from database import mongodb, seed_data
from services import booking_service, equipment_service
from services.booking_service import BookingError
from utils import datetime_utils as dtu

st.set_page_config(
    page_title="AI Equipment Booking Assistant",
    page_icon="🎒",
    layout="wide",
)


# ---------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------


def init_session():
    defaults = {
        "messages": [],
        "pending_action": None,
        "user_name": "Guest",
        "db_error": None,
        "db_checked": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def flash(message, level="success"):
    """Store a message that will be shown after the next rerun."""
    st.session_state["_flash"] = (level, message)


def show_flash():
    item = st.session_state.pop("_flash", None)
    if item:
        level, message = item
        getattr(st, level, st.info)(message)


@st.cache_resource(show_spinner=False)
def create_indexes_once():
    mongodb.create_indexes()
    return True


def check_database_once():
    """Try to connect once and remember the result."""
    if st.session_state.db_checked:
        return
    st.session_state.db_checked = True
    try:
        create_indexes_once()
        ok, message = mongodb.ping_database()
        st.session_state.db_error = None if ok else message
    except Exception as exc:
        st.session_state.db_error = str(exc)


def require_database():
    """Show a friendly setup message when MongoDB is not available."""
    if st.session_state.db_error:
        st.error(
            "MongoDB is not connected. Add your MongoDB Atlas connection "
            "string to `.env` and restart the app."
        )
        with st.expander("Show connection error"):
            st.code(st.session_state.db_error)
        return False
    return True


def reservation_rows(reservations):
    """Turn reservation data into simple table rows."""
    return [
        {
            "Booking ID": item["booking_id"],
            "User": item["user_name"],
            "Equipment": item["equipment_name"],
            "Date": item["booking_date"],
            "Time": item["time_range"],
            "Status": item["status"].title(),
            "Last updated": item["updated_at"],
        }
        for item in reservations
    ]


# ---------------------------------------------------------------------
# Chat handlers
# ---------------------------------------------------------------------


def execute_pending(confirmed):
    """Run or discard the action the user was asked to confirm."""
    pending = st.session_state.pending_action
    if not pending:
        return

    st.session_state.pending_action = None

    if not confirmed:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "No problem — I cancelled that action. Nothing was changed.",
            }
        )
        return

    try:
        result = tools.execute_pending_action(pending)
    except Exception as exc:
        result = {"ok": False, "message": f"⚠️ Something went wrong: {exc}"}

    st.session_state.messages.append(
        {"role": "assistant", "content": result.get("message", "Done.")}
    )


def handle_user_message(text):
    """Process one message from the chat input."""
    text = text.strip()
    if not text:
        return

    st.session_state.messages.append({"role": "user", "content": text})
    pending = st.session_state.pending_action

    if pending:
        if llm.is_confirmation(text):
            execute_pending(True)
            return
        if llm.is_rejection(text):
            execute_pending(False)
            return
        # A completely new request replaces the old pending action.
        st.session_state.pending_action = None

    try:
        with st.spinner("Checking the database..."):
            result = llm.run_chat_agent(
                text,
                st.session_state.messages[:-1],
                st.session_state.user_name,
            )
        st.session_state.messages.append(
            {"role": "assistant", "content": result["reply"]}
        )
        st.session_state.pending_action = result.get("pending_action")
    except llm.ChatbotError as exc:
        st.session_state.messages.append(
            {"role": "assistant", "content": f"⚠️ {exc}"}
        )
    except Exception as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"⚠️ Something went wrong: {exc}",
            }
        )


# ---------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------


def chat_tab():
    st.subheader("💬 Chat with the booking assistant")
    st.caption(
        "Try: “Is a projector available tomorrow from 10 AM to 12 PM?” or "
        "“Book a laptop tomorrow from 9 to 11.”"
    )

    if st.session_state.db_error:
        st.warning(
            "MongoDB is not connected, so the assistant cannot read or save "
            "real reservations yet."
        )
    if not settings.GROQ_API_KEY:
        st.info(
            "Add GROQ_API_KEY to your .env file to enable the AI assistant."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if st.session_state.pending_action:
        st.info(
            "Please confirm the action shown above, or reply **yes** / **no** "
            "in the chat."
        )
        col1, col2 = st.columns(2)
        if col1.button("✅ Confirm", type="primary", width="stretch"):
            execute_pending(True)
            st.rerun()
        if col2.button("❌ Cancel", width="stretch"):
            execute_pending(False)
            st.rerun()

    prompt = st.chat_input(
        "Ask about availability, bookings, changes or cancellations..."
    )
    if prompt:
        handle_user_message(prompt)
        st.rerun()


def dashboard_tab():
    st.subheader("📊 Dashboard")
    if not require_database():
        return

    try:
        stats = booking_service.get_dashboard_stats()
    except Exception as exc:
        st.error(f"Could not load dashboard data: {exc}")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total equipment", stats["total_equipment"])
    col2.metric("Total reservations", stats["total_reservations"])
    col3.metric("Active reservations", stats["active_reservations"])
    col4.metric("Cancelled reservations", stats["cancelled_reservations"])
    st.caption(f"{stats['total_units']} individual equipment units in total.")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Reservations by equipment")
        counts = booking_service.count_reservations_by_equipment()
        if counts:
            st.bar_chart(counts)
        else:
            st.info("No reservations have been created yet.")

    with right:
        st.subheader("Upcoming active bookings")
        upcoming = booking_service.get_upcoming_reservations(limit=8)
        if upcoming:
            st.dataframe(reservation_rows(upcoming), hide_index=True)
        else:
            st.info("No upcoming active bookings.")


def equipment_tab():
    st.subheader("📦 Equipment")
    if not require_database():
        return

    try:
        equipment = equipment_service.get_all_equipment()
    except Exception as exc:
        st.error(f"Could not load equipment: {exc}")
        return

    if equipment:
        st.dataframe(
            [
                {
                    "ID": item.get("equipment_id", ""),
                    "Equipment": item.get("equipment_name", ""),
                    "Category": item.get("category", ""),
                    "Total quantity": item.get("total_quantity", 1),
                    "Status": item.get("status", "available").title(),
                }
                for item in equipment
            ],
            hide_index=True,
        )
        st.caption(
            "Live availability is calculated from active reservations below."
        )
    else:
        st.info(
            "No equipment found. Use “Load sample equipment” in the sidebar "
            "or add an item below."
        )

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Add equipment")
        with st.form("add_equipment_form", clear_on_submit=True):
            name = st.text_input("Equipment name")
            category = st.text_input("Category", value="General")
            quantity = st.number_input(
                "Total quantity", min_value=1, max_value=100, value=1
            )
            description = st.text_area("Description", height=80)
            submitted = st.form_submit_button("Add equipment")

        if submitted:
            try:
                created = equipment_service.add_equipment(
                    name, category, description, quantity
                )
                flash(
                    f"Added {created['equipment_name']} "
                    f"({created['equipment_id']})."
                )
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    with right:
        st.subheader("Check availability")
        check_date = st.date_input(
            "Date", value=dtu.today(), min_value=dtu.today()
        )
        col_start, col_end = st.columns(2)
        start = col_start.time_input("Start", value=dt_time(10, 0))
        end = col_end.time_input("End", value=dt_time(12, 0))

        if st.button("Check availability", type="primary"):
            try:
                results = booking_service.availability_for_all(
                    check_date,
                    start.strftime("%H:%M"),
                    end.strftime("%H:%M"),
                )
                st.dataframe(
                    [
                        {
                            "Equipment": item["equipment_name"],
                            "Category": item["category"],
                            "Free units": item["available_units"],
                            "Total units": item["total_quantity"],
                        }
                        for item in results
                    ],
                    hide_index=True,
                )
                if not results:
                    st.info(
                        "No equipment found. Load sample data from the sidebar "
                        "or add equipment above."
                    )
            except (BookingError, ValueError) as exc:
                st.error(str(exc))


def reservations_tab():
    st.subheader("📅 Reservations")
    if not require_database():
        return

    try:
        equipment_names = ["All"] + equipment_service.get_all_equipment_names()
    except Exception as exc:
        st.error(f"Could not load equipment names: {exc}")
        return

    col1, col2, col3 = st.columns([2, 2, 1])
    booking_id = col1.text_input(
        "Search by booking ID", placeholder="For example BK1001"
    )
    equipment_filter = col2.selectbox("Filter by equipment", equipment_names)
    status_filter = col3.selectbox("Status", ["All", "active", "cancelled"])

    try:
        if booking_id.strip():
            reservations = booking_service.get_reservations(
                booking_id=booking_id.strip()
            )
        else:
            reservations = booking_service.get_reservations(
                equipment_name=(
                    None if equipment_filter == "All" else equipment_filter
                ),
                status=None if status_filter == "All" else status_filter,
            )
        reservations = [
            booking_service.serialize_reservation(item)
            for item in reservations
        ]
    except Exception as exc:
        st.error(f"Could not load reservations: {exc}")
        return

    if not reservations:
        if booking_id.strip():
            st.warning(f"No reservation found with ID {booking_id.upper()}.")
        else:
            st.info("No reservations match these filters.")
        return

    st.caption(f"{len(reservations)} reservation(s) found.")
    st.dataframe(reservation_rows(reservations), hide_index=True)

    if len(reservations) == 1:
        item = reservations[0]
        st.subheader("Reservation details")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Booking ID", item["booking_id"])
        col2.metric("Equipment", item["equipment_name"])
        col3.metric("Status", item["status"].title())
        col4.metric("Date", item["booking_date"])
        st.markdown(
            f"**User:** {item['user_name']}  \n"
            f"**Time:** {item['time_range']}  \n"
            f"**Created:** {item['created_at']}  \n"
            f"**Updated:** {item['updated_at']}"
        )


# ---------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------


def sidebar():
    with st.sidebar:
        st.title("🎒 Booking Assistant")
        st.caption("AI-powered equipment reservations")

        st.subheader("Your profile")
        current_name = st.text_input(
            "Your name", value=st.session_state.user_name, max_chars=60
        )
        new_name = current_name.strip() or "Guest"
        if new_name != st.session_state.user_name:
            st.session_state.user_name = new_name
            # A pending action belongs to the previous user.
            st.session_state.pending_action = None
        st.caption("Your name is used to identify your bookings.")

        st.divider()
        st.subheader("Connections")
        check_database_once()
        if st.session_state.db_error:
            st.error("MongoDB: not connected")
        else:
            st.success("MongoDB: connected")
        if settings.GROQ_API_KEY:
            st.success("Groq API key: loaded")
        else:
            st.warning("Groq API key: missing")
        st.caption(f"Model: {settings.GROQ_MODEL}")

        if st.button("Load sample equipment", width="stretch"):
            try:
                result = seed_data.seed_equipment()
                flash(
                    f"Sample data ready: {result['inserted']} inserted, "
                    f"{result['skipped']} already existed."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load sample data: {exc}")

        st.divider()
        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.session_state.pending_action = None
            st.rerun()

        with st.expander("Setup help"):
            st.markdown(
                "- Add `MONGODB_URI` and `GROQ_API_KEY` to `.env`.\n"
                "- Run `python -m database.seed_data` once.\n"
                "- See README.md for the full setup guide."
            )


def main():
    init_session()
    sidebar()
    show_flash()

    tab_chat, tab_dashboard, tab_equipment, tab_reservations = st.tabs(
        [
            "💬 AI Assistant",
            "📊 Dashboard",
            "📦 Equipment",
            "📅 Reservations",
        ]
    )

    with tab_chat:
        chat_tab()
    with tab_dashboard:
        dashboard_tab()
    with tab_equipment:
        equipment_tab()
    with tab_reservations:
        reservations_tab()


if __name__ == "__main__":
    main()
