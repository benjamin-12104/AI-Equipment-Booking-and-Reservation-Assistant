"""Deterministic backend tests for the equipment booking assistant.

These tests use mongomock, so they run without a real MongoDB Atlas
connection and without a Groq API key:

    pytest -v

The LLM-dependent evaluation lives in evaluation/evaluator.py and is
run separately with a real API key.
"""

from datetime import date, timedelta
import json
from types import SimpleNamespace

import mongomock
import pytest

from chatbot import llm, tools
from config import settings
from database import mongodb
from evaluation import evaluator
from evaluation.test_cases import LLM_CASES
from services import booking_service, equipment_service
from services.booking_service import BookingError
from utils import datetime_utils as dtu

SAMPLE_EQUIPMENT = [
    {
        "equipment_id": "EQ001",
        "equipment_name": "Projector",
        "category": "Display",
        "description": "Test projector",
        "total_quantity": 2,
        "available": True,
        "status": "available",
    },
    {
        "equipment_id": "EQ002",
        "equipment_name": "Laptop",
        "category": "Computer",
        "description": "Test laptop",
        "total_quantity": 2,
        "available": True,
        "status": "available",
    },
    {
        "equipment_id": "EQ003",
        "equipment_name": "DSLR Camera",
        "category": "Camera",
        "description": "Test camera",
        "total_quantity": 1,
        "available": True,
        "status": "available",
    },
    {
        "equipment_id": "EQ004",
        "equipment_name": "Speaker",
        "category": "Audio",
        "description": "Test speaker",
        "total_quantity": 1,
        "available": True,
        "status": "available",
    },
]


@pytest.fixture
def database(monkeypatch):
    """Give each test a fresh in-memory database."""
    client = mongomock.MongoClient()
    db = client["equipment_booking_db"]
    monkeypatch.setattr(mongodb, "get_database", lambda: db)
    mongodb.create_indexes()
    db["equipment"].insert_many([dict(item) for item in SAMPLE_EQUIPMENT])
    return db


def future_date(days=10):
    return (dtu.today() + timedelta(days=days)).isoformat()


def make_booking(user="alice", equipment="Projector", day=None, start="10:00", end="11:00"):
    return booking_service.create_booking(
        user,
        equipment,
        day or future_date(),
        start,
        end,
        confirm=True,
    )


# ---------------------------------------------------------------------
# Date and time helpers
# ---------------------------------------------------------------------


def test_parse_relative_dates():
    assert dtu.parse_date("today") == dtu.today()
    assert dtu.parse_date("tomorrow") == dtu.today() + timedelta(days=1)
    assert dtu.parse_date("2026-12-14") == date(2026, 12, 14)

    next_monday = dtu.parse_date("next monday")
    assert next_monday.weekday() == 0
    assert next_monday > dtu.today()


def test_parse_time_formats():
    assert dtu.parse_time("10") == "10:00"
    assert dtu.parse_time("10 AM") == "10:00"
    assert dtu.parse_time("2 pm") == "14:00"
    assert dtu.parse_time("12 AM") == "00:00"
    assert dtu.parse_time("12 PM") == "12:00"
    assert dtu.parse_time("09:30") == "09:30"


def test_parse_time_rejects_bad_values():
    with pytest.raises(ValueError):
        dtu.parse_time("25:00")
    with pytest.raises(ValueError):
        dtu.parse_time("half past ten")
    with pytest.raises(ValueError):
        dtu.parse_date("someday")


def test_validate_slot_rejects_past_and_reversed_times():
    with pytest.raises(ValueError):
        dtu.validate_booking_slot(
            (dtu.today() - timedelta(days=1)).isoformat(), "10:00", "11:00"
        )
    with pytest.raises(ValueError):
        dtu.validate_booking_slot(future_date(), "12:00", "11:00")


# ---------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------


def test_overlap_rule_and_touching_slots():
    # Partial overlap.
    assert booking_service.slots_overlap("11:00", "13:00", "10:00", "12:00")
    # Touching boundaries do not overlap.
    assert not booking_service.slots_overlap("12:00", "14:00", "10:00", "12:00")
    assert not booking_service.slots_overlap("08:00", "10:00", "10:00", "12:00")
    # Complete overlap.
    assert booking_service.slots_overlap("10:00", "14:00", "10:00", "14:00")


def test_count_overlapping_slots_ignores_cancelled_bookings():
    reservations = [
        {"booking_id": "BK1", "status": "active", "start_time": "10:00", "end_time": "12:00"},
        {"booking_id": "BK2", "status": "cancelled", "start_time": "10:00", "end_time": "12:00"},
    ]
    assert booking_service.count_overlapping_slots(
        reservations, "10:30", "11:30"
    ) == 1


def test_booking_with_no_conflict_succeeds(database):
    booking = make_booking(start="10:00", end="12:00")
    assert booking["status"] == "active"

    # The next booking starts exactly when the first one ends.
    second = make_booking(user="bob", start="12:00", end="14:00")
    assert second["status"] == "active"
    assert second["booking_id"] != booking["booking_id"]


def test_overlapping_booking_is_rejected(database):
    make_booking(equipment="DSLR Camera", start="10:00", end="12:00")
    with pytest.raises(BookingError):
        make_booking(user="bob", equipment="DSLR Camera", start="11:00", end="13:00")


def test_quantity_allows_multiple_units(database):
    # Laptop has total_quantity = 2.
    first = make_booking(equipment="Laptop", start="10:00", end="11:00")
    second = make_booking(user="bob", equipment="Laptop", start="10:00", end="11:00")

    availability = booking_service.check_availability(
        "Laptop", future_date(), "10:00", "11:00"
    )
    assert availability["available_units"] == 0
    assert availability["available"] is False

    with pytest.raises(BookingError):
        make_booking(user="charlie", equipment="Laptop", start="10:00", end="11:00")

    assert first["booking_id"] != second["booking_id"]


# ---------------------------------------------------------------------
# Booking creation and validation
# ---------------------------------------------------------------------


def test_create_booking_requires_confirmation(database):
    with pytest.raises(BookingError):
        booking_service.create_booking(
            "alice", "Projector", future_date(), "10:00", "11:00", confirm=False
        )
    assert database["reservations"].count_documents({}) == 0


def test_create_booking_saves_expected_fields(database):
    booking = make_booking()

    assert booking["booking_id"].startswith("BK")
    assert booking["user_name"] == "alice"
    assert booking["equipment_name"] == "Projector"
    assert booking["start_time"] == "10:00"
    assert booking["end_time"] == "11:00"
    assert booking["status"] == "active"
    assert dtu.parse_date(booking["booking_date"]) == dtu.parse_date(future_date())
    assert database["reservations"].count_documents({}) == 1


def test_booking_validation_rejects_bad_requests(database):
    with pytest.raises(BookingError):
        make_booking(day=(dtu.today() - timedelta(days=1)).isoformat())

    with pytest.raises(BookingError):
        make_booking(start="14:00", end="13:00")

    with pytest.raises(BookingError):
        make_booking(equipment="Teleporter")

    with pytest.raises(BookingError):
        booking_service.create_booking(
            "", "Projector", future_date(), "10:00", "11:00", confirm=True
        )


def test_check_availability_reports_free_units(database):
    make_booking(equipment="Projector", start="10:00", end="12:00")

    result = booking_service.check_availability(
        "projector", future_date(), "10:30", "11:30"
    )
    assert result["available"] is True
    assert result["available_units"] == 1
    assert result["total_quantity"] == 2
    assert result["conflicting_booking_ids"]

    free = booking_service.check_availability(
        "projector", future_date(), "13:00", "14:00"
    )
    assert free["available_units"] == 2


# ---------------------------------------------------------------------
# Reading reservations
# ---------------------------------------------------------------------


def test_get_reservations_filters(database):
    first = make_booking(user="alice", equipment="Projector", start="09:00", end="10:00")
    second = make_booking(user="bob", equipment="Laptop", start="11:00", end="12:00")
    booking_service.cancel_booking(second["booking_id"], user_name="bob", confirm=True)

    by_user = booking_service.get_reservations(user_name="alice")
    assert [item["booking_id"] for item in by_user] == [first["booking_id"]]

    cancelled = booking_service.get_reservations(status="cancelled")
    assert [item["booking_id"] for item in cancelled] == [second["booking_id"]]

    by_equipment = booking_service.get_reservations(equipment_name="laptop")
    assert [item["booking_id"] for item in by_equipment] == [second["booking_id"]]

    by_id = booking_service.get_reservations(booking_id=first["booking_id"].lower())
    assert [item["booking_id"] for item in by_id] == [first["booking_id"]]

    assert len(booking_service.get_reservations(booking_date=future_date())) == 2


def test_serialize_reservation_has_display_fields(database):
    booking = make_booking()
    data = booking_service.serialize_reservation(booking)

    assert data["booking_id"] == booking["booking_id"]
    assert data["booking_date_iso"] == future_date()
    assert "10:00 AM" in data["time_range"]
    assert data["status"] == "active"


def test_dashboard_stats(database):
    make_booking()
    cancelled = make_booking(user="bob", equipment="Laptop")
    booking_service.cancel_booking(cancelled["booking_id"], user_name="bob", confirm=True)

    stats = booking_service.get_dashboard_stats()
    assert stats["total_equipment"] == len(SAMPLE_EQUIPMENT)
    assert stats["total_reservations"] == 2
    assert stats["active_reservations"] == 1
    assert stats["cancelled_reservations"] == 1


# ---------------------------------------------------------------------
# Modifying reservations
# ---------------------------------------------------------------------


def test_modify_booking_success(database):
    booking = make_booking(equipment="DSLR Camera", start="10:00", end="11:00")

    updated = booking_service.modify_booking(
        booking["booking_id"],
        user_name="alice",
        new_start_time="15:00",
        new_end_time="16:30",
        confirm=True,
    )

    assert updated["start_time"] == "15:00"
    assert updated["end_time"] == "16:30"
    assert updated["status"] == "active"
    assert updated["updated_at"] is not None


def test_modify_booking_rejects_conflicts(database):
    first = make_booking(
        user="alice", equipment="DSLR Camera", start="10:00", end="11:00"
    )
    make_booking(user="bob", equipment="DSLR Camera", start="12:00", end="13:00")

    with pytest.raises(BookingError):
        booking_service.modify_booking(
            first["booking_id"],
            user_name="alice",
            new_start_time="12:30",
            new_end_time="13:30",
            confirm=True,
        )


def test_modify_booking_requires_confirmation_and_existing_record(database):
    booking = make_booking()

    with pytest.raises(BookingError):
        booking_service.modify_booking(
            booking["booking_id"], new_start_time="15:00", confirm=False
        )

    with pytest.raises(BookingError):
        booking_service.modify_booking(
            "BK999999", new_start_time="15:00", confirm=True
        )


def test_modify_booking_enforces_ownership(database):
    booking = make_booking(user="alice")
    with pytest.raises(BookingError):
        booking_service.modify_booking(
            booking["booking_id"],
            user_name="bob",
            new_start_time="15:00",
            confirm=True,
        )


def test_preview_modify_does_not_write(database):
    booking = make_booking()

    preview = booking_service.preview_booking_change(
        booking["booking_id"],
        user_name="alice",
        new_start_time="16:00",
        new_end_time="17:00",
    )
    assert preview["start_time"] == "16:00"

    stored = booking_service.get_reservation(booking["booking_id"])
    assert stored["start_time"] == "10:00"


# ---------------------------------------------------------------------
# Cancelling reservations
# ---------------------------------------------------------------------


def test_cancel_booking_keeps_record(database):
    booking = make_booking(equipment="DSLR Camera", start="10:00", end="11:00")

    cancelled = booking_service.cancel_booking(
        booking["booking_id"], user_name="alice", confirm=True
    )
    assert cancelled["status"] == "cancelled"
    assert database["reservations"].count_documents({}) == 1

    # The slot can be booked again after cancellation.
    rebooked = make_booking(user="bob", equipment="DSLR Camera", start="10:00", end="11:00")
    assert rebooked["status"] == "active"

    with pytest.raises(BookingError):
        booking_service.cancel_booking(
            booking["booking_id"], user_name="alice", confirm=True
        )


def test_cancel_booking_validation(database):
    booking = make_booking()

    with pytest.raises(BookingError):
        booking_service.cancel_booking(booking["booking_id"], confirm=False)

    with pytest.raises(BookingError):
        booking_service.cancel_booking(
            booking["booking_id"], user_name="bob", confirm=True
        )

    with pytest.raises(BookingError):
        booking_service.cancel_booking("BK999999", confirm=True)


# ---------------------------------------------------------------------
# Confirmation workflow used by the chatbot
# ---------------------------------------------------------------------


def test_pending_action_does_not_write_until_confirmed(database):
    pending, error = tools.build_pending_action(
        "create_booking",
        {
            "equipment_name": "Projector",
            "booking_date": future_date(),
            "start_time": "10:00",
            "end_time": "11:00",
        },
        "alice",
    )

    assert error is None
    assert pending is not None
    assert "Book **Projector**" in pending["summary"]
    assert database["reservations"].count_documents({}) == 0

    result = tools.execute_pending_action(pending)
    assert result["ok"] is True
    assert database["reservations"].count_documents({}) == 1
    assert result["booking"]["status"] == "active"


def test_pending_action_rejects_unavailable_slot(database):
    make_booking(equipment="DSLR Camera", start="10:00", end="11:00")

    pending, error = tools.build_pending_action(
        "create_booking",
        {
            "equipment_name": "DSLR Camera",
            "booking_date": future_date(),
            "start_time": "10:30",
            "end_time": "11:30",
        },
        "bob",
    )

    assert pending is None
    assert error["ok"] is False
    assert "overlap" in error["message"].lower()


def test_confirmed_action_is_revalidated(database):
    pending, _ = tools.build_pending_action(
        "create_booking",
        {
            "equipment_name": "DSLR Camera",
            "booking_date": future_date(),
            "start_time": "10:00",
            "end_time": "11:00",
        },
        "alice",
    )

    # Someone else books the slot before Alice confirms.
    make_booking(user="bob", equipment="DSLR Camera", start="10:00", end="11:00")

    result = tools.execute_pending_action(pending)
    assert result["ok"] is False
    assert database["reservations"].count_documents({"user_name": "alice"}) == 0


def test_pending_cancel_and_modify(database):
    booking = make_booking(equipment="DSLR Camera", start="10:00", end="11:00")

    modify_pending, error = tools.build_pending_action(
        "modify_booking",
        {
            "booking_id": booking["booking_id"],
            "new_start_time": "16:00",
            "new_end_time": "17:00",
        },
        "alice",
    )
    assert error is None
    modify_result = tools.execute_pending_action(modify_pending)
    assert modify_result["ok"] is True
    assert modify_result["booking"]["start_time"] == "16:00"

    cancel_pending, error = tools.build_pending_action(
        "cancel_booking",
        {"booking_id": booking["booking_id"]},
        "alice",
    )
    assert error is None
    cancel_result = tools.execute_pending_action(cancel_pending)
    assert cancel_result["ok"] is True
    assert cancel_result["booking"]["status"] == "cancelled"


def test_add_equipment_and_duplicate_validation(database):
    created = equipment_service.add_equipment("Whiteboard", "Display", "For notes", 2)
    assert created["equipment_id"] == "EQ005"
    assert created["total_quantity"] == 2

    with pytest.raises(ValueError):
        equipment_service.add_equipment("whiteboards", "Display", "", 2)
    with pytest.raises(ValueError):
        equipment_service.add_equipment("Bad Item", "Display", "", 0)


# ---------------------------------------------------------------------
# Agent loop (fake Groq client, no API calls)
# ---------------------------------------------------------------------


def fake_response(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def fake_tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


def install_fake_groq(monkeypatch, responses):
    """Replace the Groq client and record the messages sent to it."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    completions = SimpleNamespace(create=create)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    monkeypatch.setattr(llm, "get_groq_client", lambda: client)
    return calls


def test_agent_read_tool_round_trip(database, monkeypatch):
    responses = [
        fake_response(
            tool_calls=[
                fake_tool_call(
                    "check_availability",
                    {
                        "equipment_name": "Projector",
                        "booking_date": future_date(),
                        "start_time": "10:00",
                        "end_time": "11:00",
                    },
                )
            ]
        ),
        fake_response(content="The projector is available."),
    ]
    calls = install_fake_groq(monkeypatch, responses)

    result = llm.run_chat_agent(
        "Is a projector available?", [], "alice"
    )

    assert result["reply"] == "The projector is available."
    assert result["pending_action"] is None
    assert len(calls) == 2

    # The second request must include the tool result.
    tool_messages = [
        message for message in calls[1]["messages"] if message["role"] == "tool"
    ]
    assert len(tool_messages) == 1
    assert "available_units" in tool_messages[0]["content"]


def test_agent_returns_pending_action_without_writing(database, monkeypatch):
    responses = [
        fake_response(
            tool_calls=[
                fake_tool_call(
                    "create_booking",
                    {
                        "equipment_name": "Projector",
                        "booking_date": future_date(),
                        "start_time": "10:00",
                        "end_time": "11:00",
                    },
                )
            ]
        )
    ]
    install_fake_groq(monkeypatch, responses)

    result = llm.run_chat_agent(
        "Book a projector from 10 to 11.", [], "alice"
    )

    assert result["pending_action"]["tool"] == "create_booking"
    assert "Reply **yes**" in result["reply"]
    assert database["reservations"].count_documents({}) == 0

    confirmed = tools.execute_pending_action(result["pending_action"])
    assert confirmed["ok"] is True
    assert database["reservations"].count_documents({}) == 1


def test_agent_sends_validation_errors_back_to_the_llm(database, monkeypatch):
    responses = [
        fake_response(
            tool_calls=[
                fake_tool_call(
                    "create_booking", {"equipment_name": "Projector"}
                )
            ]
        ),
        fake_response(content="What date and time would you like?"),
    ]
    calls = install_fake_groq(monkeypatch, responses)

    result = llm.run_chat_agent("Book a projector.", [], "alice")

    assert result["reply"] == "What date and time would you like?"
    assert result["pending_action"] is None
    tool_message = [
        message for message in calls[1]["messages"] if message["role"] == "tool"
    ][0]
    assert "required" in tool_message["content"].lower()


def test_confirmation_phrase_detection():
    assert llm.is_confirmation("yes")
    assert llm.is_confirmation("y")
    assert llm.is_confirmation("Yes, please book it")
    assert llm.is_confirmation("confirm")
    assert not llm.is_confirmation("no")
    assert llm.is_rejection("no")
    assert llm.is_rejection("n")
    assert llm.is_rejection("cancel that")
    assert not llm.is_rejection("yes")


def test_get_equipment_tool_lists_and_filters(database):
    result = tools.execute_read_tool("get_equipment", {}, "alice")
    assert result["ok"] is True
    assert result["count"] == len(SAMPLE_EQUIPMENT)

    audio = tools.execute_read_tool(
        "get_equipment", {"category": "Audio"}, "alice"
    )
    assert audio["ok"] is True
    assert [item["equipment_name"] for item in audio["equipment"]] == ["Speaker"]

    # Date/time fields must be supplied together.
    error = tools.execute_read_tool(
        "get_equipment", {"booking_date": future_date()}, "alice"
    )
    assert error["ok"] is False


def test_get_equipment_tool_reports_live_availability(database):
    make_booking(equipment="DSLR Camera", start="10:00", end="11:00")

    result = tools.execute_read_tool(
        "get_equipment",
        {
            "booking_date": future_date(),
            "start_time": "10:15",
            "end_time": "10:45",
        },
        "alice",
    )
    assert result["ok"] is True
    camera = next(
        item
        for item in result["equipment"]
        if item["equipment_name"] == "DSLR Camera"
    )
    assert camera["available_units"] == 0


def test_get_reservations_tool(database):
    booking = make_booking()

    result = tools.execute_read_tool(
        "get_reservations", {"user_name": "alice"}, "alice"
    )
    assert result["ok"] is True
    assert result["count"] == 1
    assert result["reservations"][0]["booking_id"] == booking["booking_id"]
    assert "10:00 AM" in result["reservations"][0]["time_range"]

    missing = tools.execute_read_tool(
        "get_reservations", {"booking_id": "BK999999"}, "alice"
    )
    assert missing["ok"] is True
    assert missing["count"] == 0


# ---------------------------------------------------------------------
# Evaluation module logic (fake predictions, no API calls)
# ---------------------------------------------------------------------


def test_llm_evaluation_calculates_metrics_from_results(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")

    # Build fake predictions that match every expected answer.
    predictions = {
        case["message"]: {
            "tool": case["expected_tool"],
            "arguments": dict(case.get("expected_entities") or {}),
        }
        for case in LLM_CASES
    }

    calls = []

    def fake_preview(message):
        calls.append(message)
        return predictions[message]

    monkeypatch.setattr(llm, "preview_intent_and_entities", fake_preview)

    report = evaluator.run_llm_evaluation()

    assert report["intent_accuracy"] == 100.0
    assert report["entity_accuracy"] == 100.0
    assert report["total"] == len(LLM_CASES) + len(
        [case for case in LLM_CASES if case.get("expected_entities")]
    )
    assert report["passed"] == report["total"]
    assert report["failed"] == 0
    assert len(calls) == len(LLM_CASES)  # one API call per message
    assert report["api_calls"] == len(LLM_CASES)


def test_llm_evaluation_is_not_hardcoded(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        llm,
        "preview_intent_and_entities",
        lambda message: {"tool": "wrong_tool", "arguments": {}},
    )

    report = evaluator.run_llm_evaluation()

    assert report["intent_accuracy"] == 0.0
    assert report["entity_accuracy"] == 0.0
    assert report["passed"] == 0
    assert report["failed"] == report["total"]
