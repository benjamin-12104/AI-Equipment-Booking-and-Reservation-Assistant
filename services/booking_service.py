"""Reservation database operations and booking conflict detection.

Booking rules live here, not in the LLM. Every tool call must pass
through these functions, so the chatbot cannot create an overlapping
reservation even if it misunderstands the request.
"""

import re
from datetime import datetime, timezone

from database import mongodb
from services import equipment_service
from utils import datetime_utils as dtu

ACTIVE_STATUS = "active"
CANCELLED_STATUS = "cancelled"
VALID_STATUSES = (ACTIVE_STATUS, CANCELLED_STATUS)


class BookingError(Exception):
    """A friendly error that can be shown to the user."""


def _reservations():
    return mongodb.get_collection("reservations")


def _equipment():
    return mongodb.get_collection("equipment")


def normalize_booking_id(booking_id):
    """Accept 'bk1001', 'BK1001' or '1001' and return 'BK1001'."""
    text = str(booking_id or "").strip().upper().replace(" ", "")
    if text.isdigit():
        text = "BK" + text
    return text


def generate_booking_id():
    """Create the next booking ID, for example BK1005."""
    max_number = 1000
    # Parse existing IDs as numbers so the sort stays correct after BK9999.
    cursor = _reservations().find(
        {"booking_id": {"$regex": "^BK[0-9]+$"}}, {"booking_id": 1}
    )
    for reservation in cursor:
        try:
            number = int(
                re.sub(r"[^0-9]", "", reservation.get("booking_id", ""))
            )
        except (TypeError, ValueError):
            continue
        max_number = max(max_number, number)
    return f"BK{max_number + 1}"


def slots_overlap(new_start, new_end, existing_start, existing_end):
    """The overlap rule: new_start < existing_end AND new_end > existing_start.

    Touching slots (10-12 then 12-14) do NOT overlap.
    """
    return (
        dtu.time_to_minutes(new_start) < dtu.time_to_minutes(existing_end)
        and dtu.time_to_minutes(new_end) > dtu.time_to_minutes(existing_start)
    )


def count_overlapping_slots(
    reservations, start_time, end_time, exclude_booking_id=None
):
    """Count active reservations that overlap a requested time slot.

    This works on a plain Python list, so it can be tested without a
    database. Only active reservations are counted.
    """
    count = 0
    for reservation in reservations:
        if reservation.get("status", ACTIVE_STATUS) != ACTIVE_STATUS:
            continue
        if (
            exclude_booking_id
            and reservation.get("booking_id") == exclude_booking_id
        ):
            continue
        try:
            overlaps = slots_overlap(
                start_time,
                end_time,
                reservation["start_time"],
                reservation["end_time"],
            )
        except (KeyError, ValueError):
            continue
        if overlaps:
            count += 1
    return count


def _find_overlapping_reservations(
    equipment_id, booking_date, start_time, end_time, exclude_booking_id=None
):
    """Query MongoDB for active reservations that overlap a slot."""
    query = {
        "equipment_id": equipment_id,
        "booking_date": dtu.date_to_datetime(booking_date),
        "status": ACTIVE_STATUS,
    }
    if exclude_booking_id:
        query["booking_id"] = {"$ne": exclude_booking_id}

    candidates = _reservations().find(query)
    overlaps = []
    for reservation in candidates:
        if "start_time" not in reservation or "end_time" not in reservation:
            continue
        if slots_overlap(
            start_time,
            end_time,
            reservation["start_time"],
            reservation["end_time"],
        ):
            overlaps.append(reservation)
    return overlaps


def _conflict_message(equipment_name, conflicting):
    ids = ", ".join(item.get("booking_id", "?") for item in conflicting[:5])
    return (
        f"{equipment_name} is not available for that time. "
        f"It overlaps with existing reservation(s): {ids}."
    )


def check_availability(equipment_name, booking_date, start_time, end_time):
    """Check a requested slot against the real MongoDB records."""
    equipment = equipment_service.find_equipment(equipment_name)
    if not equipment:
        names = ", ".join(equipment_service.get_all_equipment_names())
        names = names or "no equipment has been added yet"
        raise BookingError(
            f"I could not find equipment called '{equipment_name}'. "
            f"Available equipment: {names}."
        )

    try:
        booking_date, start_time, end_time = dtu.validate_booking_slot(
            booking_date, start_time, end_time
        )
    except ValueError as exc:
        raise BookingError(str(exc))

    total_quantity = int(equipment.get("total_quantity", 1))
    is_bookable = (
        equipment.get("available", True)
        and equipment.get("status", "available") == "available"
    )

    if not is_bookable:
        return {
            "available": False,
            "available_units": 0,
            "total_quantity": total_quantity,
            "equipment_id": equipment["equipment_id"],
            "equipment_name": equipment["equipment_name"],
            "booking_date": booking_date.isoformat(),
            "start_time": start_time,
            "end_time": end_time,
            "conflicting_booking_ids": [],
            "message": (
                f"{equipment['equipment_name']} is currently marked as "
                f"'{equipment.get('status', 'unavailable')}' and cannot be booked."
            ),
        }

    conflicting = _find_overlapping_reservations(
        equipment["equipment_id"], booking_date, start_time, end_time
    )
    available_units = max(total_quantity - len(conflicting), 0)
    available = available_units > 0

    if available:
        message = (
            f"{equipment['equipment_name']} is available on "
            f"{dtu.format_date(booking_date)} from "
            f"{dtu.format_time(start_time)} to {dtu.format_time(end_time)}. "
            f"{available_units} of {total_quantity} unit(s) are free."
        )
    else:
        message = _conflict_message(equipment["equipment_name"], conflicting)

    return {
        "available": available,
        "available_units": available_units,
        "total_quantity": total_quantity,
        "equipment_id": equipment["equipment_id"],
        "equipment_name": equipment["equipment_name"],
        "booking_date": booking_date.isoformat(),
        "start_time": start_time,
        "end_time": end_time,
        "conflicting_booking_ids": [
            item.get("booking_id") for item in conflicting
        ],
        "message": message,
    }


def availability_for_all(booking_date, start_time, end_time):
    """Return every equipment item with the number of free units in a slot."""
    try:
        booking_date, start_time, end_time = dtu.validate_booking_slot(
            booking_date, start_time, end_time
        )
    except ValueError as exc:
        raise BookingError(str(exc))

    results = []
    for equipment in equipment_service.get_all_equipment():
        total_quantity = int(equipment.get("total_quantity", 1))
        is_bookable = (
            equipment.get("available", True)
            and equipment.get("status", "available") == "available"
        )
        if is_bookable:
            conflicting = _find_overlapping_reservations(
                equipment["equipment_id"], booking_date, start_time, end_time
            )
            available_units = max(total_quantity - len(conflicting), 0)
        else:
            available_units = 0

        item = equipment_service.serialize_equipment(
            equipment, available_units=available_units
        )
        item["booking_date"] = booking_date.isoformat()
        item["start_time"] = start_time
        item["end_time"] = end_time
        results.append(item)
    return results


def preview_new_booking(
    user_name, equipment_name, booking_date, start_time, end_time
):
    """Validate a new booking without saving it.

    The chatbot uses this to show a confirmation message first.
    """
    user_name = " ".join(str(user_name or "").split())
    if len(user_name) < 2:
        raise BookingError("Please enter your name before making a booking.")
    if len(user_name) > 60:
        raise BookingError("The user name is too long.")

    availability = check_availability(
        equipment_name, booking_date, start_time, end_time
    )
    if not availability["available"]:
        raise BookingError(availability["message"])

    return {
        **availability,
        "user_name": user_name,
    }


def create_booking(
    user_name,
    equipment_name,
    booking_date,
    start_time,
    end_time,
    confirm=False,
):
    """Create a reservation after re-checking availability.

    confirm=True is only passed by the application after the user has
    explicitly agreed to the action.
    """
    if not confirm:
        raise BookingError("Please confirm the booking before it is saved.")

    preview = preview_new_booking(
        user_name, equipment_name, booking_date, start_time, end_time
    )

    now_utc = datetime.now(timezone.utc)
    document = {
        "booking_id": "",
        "user_name": preview["user_name"],
        "equipment_id": preview["equipment_id"],
        "equipment_name": preview["equipment_name"],
        "booking_date": dtu.date_to_datetime(preview["booking_date"]),
        "start_time": preview["start_time"],
        "end_time": preview["end_time"],
        "status": ACTIVE_STATUS,
        "created_at": now_utc,
        "updated_at": now_utc,
    }

    # Try again if another user generated the same booking ID at the same time.
    # Note: the availability check and this insert are separate operations, so
    # two simultaneous requests could still race. See the README limitations.
    for _ in range(3):
        document["booking_id"] = generate_booking_id()
        try:
            _reservations().insert_one(document)
            return get_reservation(document["booking_id"])
        except Exception as exc:
            if "duplicate" not in str(exc).lower():
                raise

    raise BookingError("Could not generate a unique booking ID. Please try again.")


def get_reservation(booking_id):
    """Find one reservation by booking ID. Returns None if it does not exist."""
    normalized = normalize_booking_id(booking_id)
    if not normalized:
        return None
    return _reservations().find_one({"booking_id": normalized})


def get_reservations(
    booking_id=None,
    user_name=None,
    booking_date=None,
    status=None,
    equipment_name=None,
    limit=None,
):
    """Search reservations using simple filters."""
    query = {}

    if booking_id:
        query["booking_id"] = normalize_booking_id(booking_id)

    if user_name:
        # Case-insensitive exact match.
        query["user_name"] = {
            "$regex": f"^{re.escape(str(user_name).strip())}$",
            "$options": "i",
        }

    if booking_date:
        query["booking_date"] = dtu.date_to_datetime(booking_date)

    if status and str(status).lower() not in ("all", "any"):
        query["status"] = str(status).lower()

    if equipment_name:
        equipment = equipment_service.find_equipment(equipment_name)
        if not equipment:
            return []
        query["equipment_id"] = equipment["equipment_id"]

    cursor = _reservations().find(query).sort(
        [("booking_date", -1), ("start_time", 1)]
    )
    if limit:
        cursor = cursor.limit(int(limit))
    return list(cursor)


def serialize_reservation(reservation):
    """Convert a MongoDB reservation document into display-friendly data."""
    if not reservation:
        return None

    booking_date = reservation.get("booking_date")
    return {
        "booking_id": reservation.get("booking_id", ""),
        "user_name": reservation.get("user_name", ""),
        "equipment_id": reservation.get("equipment_id", ""),
        "equipment_name": reservation.get("equipment_name", ""),
        "booking_date": dtu.format_date(booking_date),
        "booking_date_iso": dtu.format_date_iso(booking_date),
        "start_time": reservation.get("start_time", ""),
        "end_time": reservation.get("end_time", ""),
        "time_range": (
            f"{dtu.format_time(reservation.get('start_time'))} - "
            f"{dtu.format_time(reservation.get('end_time'))}"
            if reservation.get("start_time") and reservation.get("end_time")
            else ""
        ),
        "status": reservation.get("status", ""),
        "created_at": dtu.format_timestamp(reservation.get("created_at")),
        "updated_at": dtu.format_timestamp(reservation.get("updated_at")),
    }


def _check_owner(reservation, user_name):
    if not user_name:
        return
    if equipment_service.normalize_name(
        reservation.get("user_name")
    ) != equipment_service.normalize_name(user_name):
        raise BookingError("That reservation belongs to another user.")


def preview_booking_change(
    booking_id, user_name=None, new_date=None, new_start_time=None, new_end_time=None
):
    """Validate a modification without writing it to the database."""
    booking_id = normalize_booking_id(booking_id)
    reservation = get_reservation(booking_id)
    if not reservation:
        raise BookingError(f"Reservation {booking_id} does not exist.")

    _check_owner(reservation, user_name)

    if reservation.get("status") != ACTIVE_STATUS:
        raise BookingError(
            f"Reservation {booking_id} is {reservation.get('status')} "
            "and cannot be modified."
        )

    if not any([new_date, new_start_time, new_end_time]):
        raise BookingError("Please tell me what you would like to change.")

    old_date = dtu.parse_date(reservation["booking_date"])
    target_date = dtu.parse_date(new_date) if new_date else old_date
    start_time = (
        dtu.parse_time(new_start_time)
        if new_start_time
        else reservation["start_time"]
    )
    end_time = (
        dtu.parse_time(new_end_time)
        if new_end_time
        else reservation["end_time"]
    )

    try:
        target_date, start_time, end_time = dtu.validate_booking_slot(
            target_date, start_time, end_time
        )
    except ValueError as exc:
        raise BookingError(str(exc))

    equipment = equipment_service.get_equipment_by_id(
        reservation["equipment_id"]
    )
    if not equipment:
        raise BookingError("The equipment for this reservation no longer exists.")

    if not equipment.get("available", True) or equipment.get(
        "status", "available"
    ) != "available":
        raise BookingError(
            f"{equipment['equipment_name']} is marked as "
            f"'{equipment.get('status', 'unavailable')}' and cannot be booked."
        )

    conflicting = _find_overlapping_reservations(
        reservation["equipment_id"],
        target_date,
        start_time,
        end_time,
        exclude_booking_id=booking_id,
    )
    total_quantity = int(equipment.get("total_quantity", 1))
    if len(conflicting) >= total_quantity:
        raise BookingError(_conflict_message(equipment["equipment_name"], conflicting))

    return {
        "booking_id": booking_id,
        "booking": reservation,
        "equipment": equipment,
        "booking_date": target_date,
        "start_time": start_time,
        "end_time": end_time,
        "old_date": old_date,
        "old_start_time": reservation["start_time"],
        "old_end_time": reservation["end_time"],
    }


def modify_booking(
    booking_id,
    user_name=None,
    new_date=None,
    new_start_time=None,
    new_end_time=None,
    confirm=False,
):
    """Update an existing reservation after validating the new slot."""
    if not confirm:
        raise BookingError("Please confirm the change before it is saved.")

    preview = preview_booking_change(
        booking_id,
        user_name=user_name,
        new_date=new_date,
        new_start_time=new_start_time,
        new_end_time=new_end_time,
    )

    result = _reservations().update_one(
        {
            "booking_id": preview["booking_id"],
            "status": ACTIVE_STATUS,
        },
        {
            "$set": {
                "booking_date": dtu.date_to_datetime(preview["booking_date"]),
                "start_time": preview["start_time"],
                "end_time": preview["end_time"],
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )

    if result.modified_count == 0:
        raise BookingError(
            "The reservation could not be updated. It may have been changed "
            "or cancelled by someone else."
        )

    return get_reservation(preview["booking_id"])


def preview_cancellation(booking_id, user_name=None):
    """Validate a cancellation without changing the database."""
    booking_id = normalize_booking_id(booking_id)
    reservation = get_reservation(booking_id)
    if not reservation:
        raise BookingError(f"Reservation {booking_id} does not exist.")

    _check_owner(reservation, user_name)

    if reservation.get("status") == CANCELLED_STATUS:
        raise BookingError(f"Reservation {booking_id} is already cancelled.")

    if reservation.get("status") != ACTIVE_STATUS:
        raise BookingError(
            f"Reservation {booking_id} is {reservation.get('status')} "
            "and cannot be cancelled."
        )

    return {
        "booking_id": booking_id,
        "booking": reservation,
    }


def cancel_booking(booking_id, user_name=None, confirm=False):
    """Mark a reservation as cancelled.

    The record is kept forever so booking history is not lost.
    """
    if not confirm:
        raise BookingError("Please confirm the cancellation first.")

    preview = preview_cancellation(booking_id, user_name=user_name)

    result = _reservations().update_one(
        {"booking_id": preview["booking_id"], "status": ACTIVE_STATUS},
        {
            "$set": {
                "status": CANCELLED_STATUS,
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )

    if result.modified_count == 0:
        raise BookingError(
            "The reservation could not be cancelled. It may have been "
            "changed by someone else."
        )

    return get_reservation(preview["booking_id"])


def get_dashboard_stats():
    """Numbers for the Streamlit dashboard cards."""
    equipment = list(_equipment().find({}))
    total_units = sum(int(item.get("total_quantity", 1)) for item in equipment)

    return {
        "total_equipment": len(equipment),
        "total_units": total_units,
        "total_reservations": _reservations().count_documents({}),
        "active_reservations": _reservations().count_documents(
            {"status": ACTIVE_STATUS}
        ),
        "cancelled_reservations": _reservations().count_documents(
            {"status": CANCELLED_STATUS}
        ),
    }


def get_upcoming_reservations(limit=10):
    """Return active reservations from today onwards."""
    cursor = (
        _reservations()
        .find(
            {
                "status": ACTIVE_STATUS,
                "booking_date": {
                    "$gte": dtu.date_to_datetime(dtu.today())
                },
            }
        )
        .sort([("booking_date", 1), ("start_time", 1)])
        .limit(int(limit))
    )
    return [serialize_reservation(item) for item in cursor]


def count_reservations_by_equipment():
    """Count reservations per equipment for a simple bar chart."""
    counts = {}
    for reservation in _reservations().find({}):
        name = reservation.get("equipment_name", "Unknown")
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[0]))
