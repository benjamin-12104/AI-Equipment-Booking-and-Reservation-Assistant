"""Helpers for parsing, formatting and validating dates and times.

Users (and the LLM) can send dates in different formats. These functions
turn everything into one simple format before it reaches MongoDB:

    date  -> datetime at 00:00 (the booking_date stored in the database)
    time  -> "HH:MM" string in 24-hour format

All dates are interpreted in APP_TIMEZONE (see config/settings.py).
"""

import re
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from config import settings

WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

DATE_FORMATS = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d %Y",
    "%B %d %Y",
)


def get_timezone():
    """Return the configured timezone, or UTC if it is invalid."""
    try:
        return ZoneInfo(settings.APP_TIMEZONE)
    except (ZoneInfoNotFoundError, ValueError):
        return timezone.utc


def now():
    """Current date and time in the app timezone."""
    return datetime.now(get_timezone())


def today():
    """Current date in the app timezone."""
    return now().date()


def parse_date(value):
    """Convert text such as 'tomorrow' or '2026-12-14' into a date object."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A booking date is required.")

    # Lowercase and remove commas so simple formats match easily.
    text = " ".join(value.lower().replace(",", " ").split())
    base = today()

    if text == "today":
        return base
    if text == "tomorrow":
        return base + timedelta(days=1)
    if text == "yesterday":
        return base - timedelta(days=1)

    # Handle phrases like "monday", "next monday", "this friday".
    words = text.split()
    for word in words:
        if word in WEEKDAYS:
            days_ahead = (WEEKDAYS[word] - base.weekday()) % 7
            if "next" in words and days_ahead == 0:
                days_ahead = 7
            if "last" in words:
                days_ahead = days_ahead - 7 if days_ahead else -7
            return base + timedelta(days=days_ahead)

    for date_format in DATE_FORMATS:
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue

    raise ValueError(
        f"I could not understand the date '{value}'. "
        "Please use a format like 2026-12-14 or say 'tomorrow'."
    )


def parse_time(value):
    """Convert a time into a 'HH:MM' string.

    Accepted examples: '10', '10 AM', '10:30', '2 pm', '14:00'.
    """
    if isinstance(value, time):
        return value.strftime("%H:%M")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A start and end time are required.")

    text = value.strip().lower().replace(".", "")
    match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text)
    if not match:
        raise ValueError(
            f"I could not understand the time '{value}'. "
            "Please use a format like 10:00 or 2 PM."
        )

    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    meridiem = match.group(3)

    if meridiem == "pm" and hour != 12:
        hour += 12
    if meridiem == "am" and hour == 12:
        hour = 0

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"The time '{value}' is not valid.")

    return f"{hour:02d}:{minute:02d}"


def time_to_minutes(value):
    """Turn 'HH:MM' into minutes after midnight (useful for comparisons)."""
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def date_to_datetime(value):
    """Turn a date into the datetime stored in MongoDB (midnight)."""
    parsed = parse_date(value)
    return datetime.combine(parsed, time.min)


def combine_date_and_time(date_value, time_value):
    """Combine a date and 'HH:MM' time into a naive datetime."""
    parsed_date = parse_date(date_value)
    parsed_time = datetime.strptime(parse_time(time_value), "%H:%M").time()
    return datetime.combine(parsed_date, parsed_time)


def validate_booking_slot(date_value, start_value, end_value):
    """Validate a booking slot and return (date, 'HH:MM', 'HH:MM').

    Raises ValueError with a friendly message when something is wrong.
    """
    booking_date = parse_date(date_value)
    start_time = parse_time(start_value)
    end_time = parse_time(end_value)

    if booking_date < today():
        raise ValueError("You cannot create a booking in the past.")

    if time_to_minutes(start_time) >= time_to_minutes(end_time):
        raise ValueError("The end time must be after the start time.")

    return booking_date, start_time, end_time


def format_time(value):
    """'14:00' -> '2:00 PM' for friendly display."""
    parsed = datetime.strptime(parse_time(value), "%H:%M")
    return parsed.strftime("%I:%M %p").lstrip("0")


def format_date(value):
    """Show a date like 'Mon, 14 Dec 2026'."""
    parsed = parse_date(value)
    return parsed.strftime("%a, %d %b %Y")


def format_date_iso(value):
    """Return a date as YYYY-MM-DD."""
    return parse_date(value).isoformat()


def format_timestamp(value):
    """Format a MongoDB datetime for display.

    MongoDB returns naive UTC datetimes, so we attach UTC first and then
    convert to the app timezone. This keeps the display consistent.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(get_timezone()).strftime("%d %b %Y, %I:%M %p")
