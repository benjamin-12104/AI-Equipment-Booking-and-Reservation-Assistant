"""Test cases used by the evaluation module.

The cases are plain Python data so they are easy to read and extend.

LLM_CASES is a single list so every user message is sent to Groq only
once. The same prediction is used for both the intent metric and the
entity extraction metric. This keeps the evaluation cheap: 10 messages
mean at most 10 API calls per run (and zero calls when cached).
"""

from datetime import timedelta

from utils import datetime_utils as dtu

TOMORROW = (dtu.today() + timedelta(days=1)).isoformat()

# One call per case. expected_tool=None means the assistant should ask a
# follow-up question instead of calling a tool. Cases without
# expected_entities still count for intent accuracy.
LLM_CASES = [
    {
        "message": "Is the projector available tomorrow from 10 AM to 12 PM?",
        "expected_tool": "check_availability",
        "expected_entities": {
            "equipment_name": "Projector",
            "booking_date": TOMORROW,
            "start_time": "10:00",
            "end_time": "12:00",
        },
    },
    {
        "message": "Book a laptop for 2026-12-20 from 9 AM to 11 AM.",
        "expected_tool": "create_booking",
        "expected_entities": {
            "equipment_name": "Laptop",
            "booking_date": "2026-12-20",
            "start_time": "09:00",
            "end_time": "11:00",
        },
    },
    {
        "message": "Show my bookings.",
        "expected_tool": "get_reservations",
        "expected_entities": {},
    },
    {
        "message": "Find reservation ID BK1001.",
        "expected_tool": "get_reservations",
        "expected_entities": {"booking_id": "BK1001"},
    },
    {
        "message": "Change booking BK1001 to 2026-12-21 from 2 PM to 4 PM.",
        "expected_tool": "modify_booking",
        "expected_entities": {
            "booking_id": "BK1001",
            "new_date": "2026-12-21",
            "new_start_time": "14:00",
            "new_end_time": "16:00",
        },
    },
    {
        "message": "Cancel booking BK1003.",
        "expected_tool": "cancel_booking",
        "expected_entities": {"booking_id": "BK1003"},
    },
    {
        "message": "Show me all the equipment you have.",
        "expected_tool": "get_equipment",
        "expected_entities": {},
    },
    {
        "message": "Book a projector.",
        "expected_tool": None,
        "expected_entities": {},
    },
    {
        "message": "Show all reservations for 2026-12-20.",
        "expected_tool": "get_reservations",
        "expected_entities": {"booking_date": "2026-12-20"},
    },
    {
        "message": "Is the speaker free on 2026-12-19 from 3 PM to 6 PM?",
        "expected_tool": "check_availability",
        "expected_entities": {
            "equipment_name": "Speaker",
            "booking_date": "2026-12-19",
            "start_time": "15:00",
            "end_time": "18:00",
        },
    },
]

# Category: Booking conflict scenarios (pure backend logic).
CONFLICT_CASES = [
    {
        "name": "No conflict - different time",
        "existing": [("09:00", "10:00")],
        "requested": ("11:00", "12:00"),
        "quantity": 1,
        "expected_available": True,
    },
    {
        "name": "Partial overlap",
        "existing": [("10:00", "12:00")],
        "requested": ("11:00", "13:00"),
        "quantity": 1,
        "expected_available": False,
    },
    {
        "name": "Complete overlap",
        "existing": [("10:00", "14:00")],
        "requested": ("10:00", "14:00"),
        "quantity": 1,
        "expected_available": False,
    },
    {
        "name": "Requested booking inside an existing one",
        "existing": [("09:00", "17:00")],
        "requested": ("10:00", "12:00"),
        "quantity": 1,
        "expected_available": False,
    },
    {
        "name": "Immediately after an existing booking",
        "existing": [("10:00", "12:00")],
        "requested": ("12:00", "14:00"),
        "quantity": 1,
        "expected_available": True,
    },
    {
        "name": "Immediately before an existing booking",
        "existing": [("10:00", "12:00")],
        "requested": ("08:00", "10:00"),
        "quantity": 1,
        "expected_available": True,
    },
    {
        "name": "Quantity 2 - one unit still free",
        "existing": [("10:00", "12:00")],
        "requested": ("10:30", "11:30"),
        "quantity": 2,
        "expected_available": True,
    },
    {
        "name": "Quantity 2 - both units booked",
        "existing": [("10:00", "12:00"), ("09:30", "11:00")],
        "requested": ("10:15", "10:45"),
        "quantity": 2,
        "expected_available": False,
    },
]

# Database operations are executed by evaluation/evaluator.py against
# MongoDB. These names mirror the operations that are tested.
DATABASE_CASE_NAMES = [
    "Create a valid booking",
    "Retrieve a booking by ID",
    "Reject an overlapping booking",
    "Modify an existing booking",
    "Reject a conflicting modification",
    "Cancel a booking",
    "Reject invalid booking times",
    "Handle a nonexistent booking ID",
    "Allow rebooking after cancellation",
]
