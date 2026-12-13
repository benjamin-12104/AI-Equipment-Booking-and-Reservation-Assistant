"""Tool definitions and Python functions used by the Groq LLM.

The LLM chooses a tool and extracts arguments. The Python functions
below validate everything and talk to MongoDB. The LLM never touches the
database directly.

Write actions (create, modify, cancel) are not executed immediately.
build_pending_action() validates the request and returns a summary. The
Streamlit app asks the user to confirm, then execute_pending_action()
saves the change.
"""

from services import booking_service, equipment_service
from services.booking_service import BookingError
from utils import datetime_utils as dtu

WRITE_TOOLS = {"create_booking", "modify_booking", "cancel_booking"}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_availability",
            "description": (
                "Check whether a piece of equipment has free units for a "
                "specific date and time. Always use real database data."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "equipment_name": {
                        "type": "string",
                        "description": "Equipment name, for example Projector or DSLR Camera.",
                    },
                    "booking_date": {
                        "type": "string",
                        "description": "Booking date in YYYY-MM-DD. Convert words like tomorrow first.",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "Start time in 24-hour HH:MM format.",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "End time in 24-hour HH:MM format.",
                    },
                },
                "required": [
                    "equipment_name",
                    "booking_date",
                    "start_time",
                    "end_time",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_equipment",
            "description": (
                "List equipment and categories. If a date and time are given, "
                "also return how many units are free in that time slot."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": ["string", "null"],
                        "description": "Optional category filter, for example Audio.",
                    },
                    "booking_date": {
                        "type": ["string", "null"],
                        "description": "Optional date in YYYY-MM-DD for a live availability check.",
                    },
                    "start_time": {
                        "type": ["string", "null"],
                        "description": "Optional start time in 24-hour HH:MM format.",
                    },
                    "end_time": {
                        "type": ["string", "null"],
                        "description": "Optional end time in 24-hour HH:MM format.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_booking",
            "description": (
                "Create a reservation for one unit of equipment. The backend "
                "validates the slot and the application asks the user to "
                "confirm before saving."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "equipment_name": {
                        "type": "string",
                        "description": "Equipment name, for example Projector.",
                    },
                    "booking_date": {
                        "type": "string",
                        "description": "Booking date in YYYY-MM-DD.",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "Start time in 24-hour HH:MM format.",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "End time in 24-hour HH:MM format.",
                    },
                },
                "required": [
                    "equipment_name",
                    "booking_date",
                    "start_time",
                    "end_time",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_reservations",
            "description": (
                "Find reservations by booking ID, user name, date, equipment "
                "or status. Use the logged-in user's name for 'my bookings'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {
                        "type": ["string", "null"],
                        "description": "Optional booking ID such as BK1001.",
                    },
                    "user_name": {
                        "type": ["string", "null"],
                        "description": "Optional exact user name.",
                    },
                    "booking_date": {
                        "type": ["string", "null"],
                        "description": "Optional booking date in YYYY-MM-DD.",
                    },
                    "status": {
                        "type": ["string", "null"],
                        "enum": ["active", "cancelled", None],
                        "description": "Optional reservation status.",
                    },
                    "equipment_name": {
                        "type": ["string", "null"],
                        "description": "Optional equipment name filter.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "modify_booking",
            "description": (
                "Change the date or times of an active reservation. The new "
                "slot is checked for conflicts and the user must confirm."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {
                        "type": "string",
                        "description": "Booking ID such as BK1001.",
                    },
                    "new_date": {
                        "type": ["string", "null"],
                        "description": "New date in YYYY-MM-DD. Omit to keep the same date.",
                    },
                    "new_start_time": {
                        "type": ["string", "null"],
                        "description": "New start time in 24-hour HH:MM. Omit to keep it.",
                    },
                    "new_end_time": {
                        "type": ["string", "null"],
                        "description": "New end time in 24-hour HH:MM. Omit to keep it.",
                    },
                },
                "required": ["booking_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_booking",
            "description": (
                "Cancel an active reservation. The record is kept with status "
                "cancelled, and the user must confirm first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {
                        "type": "string",
                        "description": "Booking ID such as BK1001.",
                    }
                },
                "required": ["booking_id"],
            },
        },
    },
]


def _error(message):
    return {"ok": False, "message": message}


def _required(arguments, field):
    value = arguments.get(field)
    if value is None or str(value).strip() == "":
        raise ValueError(f"The field '{field}' is required.")
    return value


def _serialize_many(reservations):
    return [
        booking_service.serialize_reservation(item)
        for item in reservations
    ]


def execute_read_tool(name, arguments, current_user):
    """Run a read-only tool and return a JSON-serializable result."""
    if not isinstance(arguments, dict):
        return _error("Tool arguments must be a JSON object.")

    try:
        if name == "check_availability":
            result = booking_service.check_availability(
                _required(arguments, "equipment_name"),
                _required(arguments, "booking_date"),
                _required(arguments, "start_time"),
                _required(arguments, "end_time"),
            )
            return {"ok": True, **result}

        if name == "get_reservations":
            reservations = booking_service.get_reservations(
                booking_id=arguments.get("booking_id"),
                user_name=arguments.get("user_name"),
                booking_date=arguments.get("booking_date"),
                status=arguments.get("status"),
                equipment_name=arguments.get("equipment_name"),
            )
            data = _serialize_many(reservations)
            if not data:
                message = "No reservations matched that search."
            else:
                message = f"Found {len(data)} reservation(s)."
            return {
                "ok": True,
                "count": len(data),
                "reservations": data,
                "message": message,
            }

        if name == "get_equipment":
            category = arguments.get("category")
            slot_values = [
                arguments.get("booking_date"),
                arguments.get("start_time"),
                arguments.get("end_time"),
            ]

            if any(slot_values) and not all(slot_values):
                return _error(
                    "Provide booking_date, start_time and end_time together "
                    "for a live availability check."
                )

            if all(slot_values):
                items = booking_service.availability_for_all(
                    arguments["booking_date"],
                    arguments["start_time"],
                    arguments["end_time"],
                )
                if items:
                    message = (
                        f"Availability for {items[0]['booking_date']} "
                        f"{dtu.format_time(items[0]['start_time'])} - "
                        f"{dtu.format_time(items[0]['end_time'])}."
                    )
                else:
                    message = "No equipment records exist yet."
            else:
                items = [
                    equipment_service.serialize_equipment(item)
                    for item in equipment_service.get_all_equipment()
                ]
                message = (
                    f"There are {len(items)} equipment types. "
                    "Ask for a date and time for exact availability."
                )

            if category:
                wanted = str(category).lower()
                items = [
                    item
                    for item in items
                    if str(item.get("category", "")).lower() == wanted
                ]

            return {
                "ok": True,
                "count": len(items),
                "equipment": items,
                "message": message,
            }

        return _error(f"Unknown tool: {name}")

    except (BookingError, ValueError) as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"Could not complete that lookup: {exc}")


def _format_pending_create(preview):
    return (
        f"Book **{preview['equipment_name']}** for "
        f"**{dtu.format_date(preview['booking_date'])}** from "
        f"**{dtu.format_time(preview['start_time'])}** to "
        f"**{dtu.format_time(preview['end_time'])}**.\n"
        f"- Booked for: {preview['user_name']}\n"
        f"- Availability right now: {preview['available_units']} of "
        f"{preview['total_quantity']} unit(s) free\n"
        f"- Availability will be checked again when you confirm."
    )


def _format_pending_modify(preview):
    old_slot = (
        f"{dtu.format_date(preview['old_date'])} "
        f"{dtu.format_time(preview['old_start_time'])} - "
        f"{dtu.format_time(preview['old_end_time'])}"
    )
    new_slot = (
        f"{dtu.format_date(preview['booking_date'])} "
        f"{dtu.format_time(preview['start_time'])} - "
        f"{dtu.format_time(preview['end_time'])}"
    )
    return (
        f"Modify reservation **{preview['booking_id']}** "
        f"({preview['equipment']['equipment_name']}):\n"
        f"- From: {old_slot}\n"
        f"- To: {new_slot}"
    )


def _format_pending_cancel(preview):
    reservation = booking_service.serialize_reservation(preview["booking"])
    return (
        f"Cancel reservation **{reservation['booking_id']}** "
        f"({reservation['equipment_name']}):\n"
        f"- Date: {reservation['booking_date']}\n"
        f"- Time: {reservation['time_range']}\n"
        f"- Booked by: {reservation['user_name']}\n"
        f"The record will be kept with status 'cancelled'."
    )


def build_pending_action(name, arguments, current_user):
    """Validate a write tool and prepare the confirmation step.

    Returns (pending_action, error_result). Exactly one is None.
    """
    if not isinstance(arguments, dict):
        return None, _error("Tool arguments must be a JSON object.")

    try:
        if name == "create_booking":
            preview = booking_service.preview_new_booking(
                current_user,
                _required(arguments, "equipment_name"),
                _required(arguments, "booking_date"),
                _required(arguments, "start_time"),
                _required(arguments, "end_time"),
            )
            pending = {
                "tool": name,
                "user_name": preview["user_name"],
                "arguments": {
                    "equipment_name": preview["equipment_name"],
                    "booking_date": preview["booking_date"],
                    "start_time": preview["start_time"],
                    "end_time": preview["end_time"],
                },
                "summary": _format_pending_create(preview),
            }
            return pending, None

        if name == "modify_booking":
            preview = booking_service.preview_booking_change(
                _required(arguments, "booking_id"),
                user_name=current_user,
                new_date=arguments.get("new_date"),
                new_start_time=arguments.get("new_start_time"),
                new_end_time=arguments.get("new_end_time"),
            )
            pending = {
                "tool": name,
                "user_name": current_user,
                "arguments": {
                    "booking_id": preview["booking_id"],
                    "new_date": dtu.format_date_iso(preview["booking_date"]),
                    "new_start_time": preview["start_time"],
                    "new_end_time": preview["end_time"],
                },
                "summary": _format_pending_modify(preview),
            }
            return pending, None

        if name == "cancel_booking":
            preview = booking_service.preview_cancellation(
                _required(arguments, "booking_id"),
                user_name=current_user,
            )
            pending = {
                "tool": name,
                "user_name": current_user,
                "arguments": {"booking_id": preview["booking_id"]},
                "summary": _format_pending_cancel(preview),
            }
            return pending, None

        return None, _error(f"Unknown write tool: {name}")

    except (BookingError, ValueError, TypeError) as exc:
        return None, _error(str(exc))
    except Exception as exc:
        return None, _error(f"Could not validate that action: {exc}")


def _booking_card(reservation):
    return (
        f"**Booking ID:** {reservation['booking_id']}\n"
        f"**Equipment:** {reservation['equipment_name']}\n"
        f"**User:** {reservation['user_name']}\n"
        f"**Date:** {reservation['booking_date']}\n"
        f"**Time:** {reservation['time_range']}\n"
        f"**Status:** {reservation['status'].title()}"
    )


def execute_pending_action(pending_action):
    """Execute a confirmed write action."""
    name = pending_action.get("tool")
    arguments = pending_action.get("arguments", {})
    user_name = pending_action.get("user_name")

    try:
        if name == "create_booking":
            reservation = booking_service.create_booking(
                user_name=user_name,
                equipment_name=arguments["equipment_name"],
                booking_date=arguments["booking_date"],
                start_time=arguments["start_time"],
                end_time=arguments["end_time"],
                confirm=True,
            )
            return {
                "ok": True,
                "action": name,
                "booking": booking_service.serialize_reservation(reservation),
                "message": (
                    "✅ **Booking confirmed!**\n\n"
                    + _booking_card(
                        booking_service.serialize_reservation(reservation)
                    )
                ),
            }

        if name == "modify_booking":
            reservation = booking_service.modify_booking(
                booking_id=arguments["booking_id"],
                user_name=user_name,
                new_date=arguments["new_date"],
                new_start_time=arguments["new_start_time"],
                new_end_time=arguments["new_end_time"],
                confirm=True,
            )
            return {
                "ok": True,
                "action": name,
                "booking": booking_service.serialize_reservation(reservation),
                "message": (
                    "✅ **Booking updated!**\n\n"
                    + _booking_card(
                        booking_service.serialize_reservation(reservation)
                    )
                ),
            }

        if name == "cancel_booking":
            reservation = booking_service.cancel_booking(
                booking_id=arguments["booking_id"],
                user_name=user_name,
                confirm=True,
            )
            return {
                "ok": True,
                "action": name,
                "booking": booking_service.serialize_reservation(reservation),
                "message": (
                    "🗑️ **Booking cancelled.**\n\n"
                    + _booking_card(
                        booking_service.serialize_reservation(reservation)
                    )
                    + "\n\nThe record is kept for booking history."
                ),
            }

        return _error("Unknown pending action.")

    except (BookingError, ValueError) as exc:
        return {"ok": False, "action": name, "message": f"⚠️ {exc}"}
    except Exception as exc:
        return {
            "ok": False,
            "action": name,
            "message": f"⚠️ Something went wrong while saving: {exc}",
        }
