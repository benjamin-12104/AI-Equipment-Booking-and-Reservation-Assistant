"""Run the project evaluations using real executions.

Nothing in this file is hardcoded: every percentage is calculated from
the results of tests that actually ran.

- Conflict detection: deterministic Python tests (no API or database).
- Database operations: real MongoDB operations with a temporary user
  and a temporary equipment record that are cleaned up afterwards.
- Intent and entity extraction: real Groq API calls (opt-in with --llm).
  Each message is sent once and reused for both metrics, so the whole
  LLM section uses at most 10 API calls. These calls only inspect the
  model's chosen tool and arguments; they never write to MongoDB.
"""

import argparse
import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from chatbot import llm
from config import settings
from database import mongodb
from evaluation.test_cases import (
    CONFLICT_CASES,
    DATABASE_CASE_NAMES,
    LLM_CASES,
)
from services import booking_service, equipment_service
from services.booking_service import BookingError
from utils import datetime_utils as dtu


def _result(name, passed, details):
    return {"name": name, "passed": bool(passed), "details": details}


def _percentage(correct, total):
    if total == 0:
        return None
    return round((correct / total) * 100, 2)


def _summary(cases):
    passed = sum(1 for case in cases if case["passed"])
    return passed, len(cases) - passed


def run_conflict_evaluation():
    """Test the overlap rule with in-memory reservation records."""
    cases = []

    for index, case in enumerate(CONFLICT_CASES):
        existing = [
            {
                "booking_id": f"TEST{index}{position}",
                "status": "active",
                "start_time": start,
                "end_time": end,
            }
            for position, (start, end) in enumerate(case["existing"])
        ]
        start, end = case["requested"]
        overlapping = booking_service.count_overlapping_slots(
            existing, start, end
        )
        available = overlapping < case["quantity"]
        passed = available == case["expected_available"]

        cases.append(
            _result(
                case["name"],
                passed,
                (
                    f"Overlapping bookings: {overlapping}; "
                    f"quantity: {case['quantity']}; "
                    f"expected available: {case['expected_available']}; "
                    f"actual available: {available}"
                ),
            )
        )

    passed, failed = _summary(cases)
    return {
        "cases": cases,
        "total": len(cases),
        "passed": passed,
        "failed": failed,
        "accuracy": _percentage(passed, len(cases)),
        "skipped_reason": None,
    }


def run_llm_evaluation():
    """Test intent classification and entity extraction with Groq.

    Each case is one message, so one message means at most one API call.
    The same prediction feeds both metrics.
    """
    if not settings.GROQ_API_KEY:
        return {
            "intent_cases": [],
            "entity_cases": [],
            "total": 0,
            "passed": 0,
            "failed": 0,
            "intent_accuracy": None,
            "entity_accuracy": None,
            "correct_fields": 0,
            "total_fields": 0,
            "api_calls": 0,
            "skipped_reason": (
                "GROQ_API_KEY is not set, so the LLM-dependent tests were "
                "not run."
            ),
        }

    # Cache by message so each sentence is sent to Groq only once.
    cache = {}

    def get_prediction(message):
        if message not in cache:
            try:
                cache[message] = {
                    "prediction": llm.preview_intent_and_entities(message)
                }
            except Exception as exc:
                cache[message] = {"error": str(exc)}
        return cache[message]

    intent_cases = []
    entity_cases = []
    intent_correct = 0
    entity_correct = 0
    correct_fields = 0
    total_fields = 0

    for case in LLM_CASES:
        entry = get_prediction(case["message"])
        prediction = entry.get("prediction", {})
        expected_tool = case["expected_tool"]

        # Intent: did the model pick the right tool (or ask a question)?
        if "error" in entry:
            intent_ok = False
            details = f"LLM error: {entry['error']}"
        else:
            actual_tool = prediction.get("tool")
            intent_ok = actual_tool == expected_tool
            details = (
                f"Expected: {expected_tool or 'ask a follow-up (no tool)'}; "
                f"actual: {actual_tool or 'no tool'}"
            )

        if intent_ok:
            intent_correct += 1
        intent_cases.append(
            _result(case["message"], intent_ok, details)
        )

        # Entity extraction: only cases that expect specific fields.
        expected_entities = case.get("expected_entities") or {}
        if not expected_entities:
            continue

        arguments = prediction.get("arguments", {}) or {}
        field_results = []
        for field, expected_value in expected_entities.items():
            actual_value = arguments.get(field)
            field_ok = (
                "error" not in entry
                and _compare_entity(field, actual_value, expected_value)
            )
            field_results.append(
                {
                    "field": field,
                    "expected": expected_value,
                    "actual": actual_value,
                    "passed": field_ok,
                }
            )
            total_fields += 1
            if field_ok:
                correct_fields += 1

        all_correct = all(item["passed"] for item in field_results)
        if all_correct:
            entity_correct += 1

        if "error" in entry:
            details = f"LLM error: {entry['error']}"
        else:
            passed_fields = sum(
                1 for item in field_results if item["passed"]
            )
            details = f"{passed_fields}/{len(field_results)} fields correct"

        entity_cases.append(
            {
                "name": case["message"],
                "passed": all_correct,
                "details": details,
                "fields": field_results,
            }
        )

    passed, failed = _summary(intent_cases + entity_cases)
    return {
        "intent_cases": intent_cases,
        "entity_cases": entity_cases,
        "total": len(intent_cases) + len(entity_cases),
        "passed": passed,
        "failed": failed,
        "intent_accuracy": _percentage(intent_correct, len(intent_cases)),
        "entity_accuracy": _percentage(correct_fields, total_fields),
        "correct_fields": correct_fields,
        "total_fields": total_fields,
        "api_calls": len(cache),
        "skipped_reason": None,
    }


def _compare_entity(field, actual, expected):
    """Compare an extracted value with the expected value."""
    if actual is None:
        return False
    try:
        if field in ("booking_date", "new_date"):
            return dtu.parse_date(actual) == dtu.parse_date(expected)
        if field in (
            "start_time",
            "end_time",
            "new_start_time",
            "new_end_time",
        ):
            return dtu.parse_time(str(actual)) == dtu.parse_time(str(expected))
        if field == "equipment_name":
            return equipment_service.names_match(actual, expected)
        if field == "booking_id":
            return booking_service.normalize_booking_id(
                actual
            ) == booking_service.normalize_booking_id(expected)
    except (ValueError, TypeError):
        return False
    return str(actual).strip().lower() == str(expected).strip().lower()


def run_database_evaluation():
    """Test create, read, modify, cancel and invalid requests against MongoDB."""
    empty_result = {
        "cases": [],
        "total": 0,
        "passed": 0,
        "failed": 0,
        "success_rate": None,
        "skipped_reason": None,
    }

    if not settings.MONGODB_URI:
        empty_result["skipped_reason"] = (
            "MONGODB_URI is not set, so database tests were not run."
        )
        return empty_result

    try:
        mongodb.get_client().admin.command("ping")
    except Exception as exc:
        empty_result["skipped_reason"] = f"Could not connect to MongoDB: {exc}"
        return empty_result

    tag = uuid4().hex[:8]
    test_user = f"eval_user_{tag}"
    test_date = (dtu.today() + timedelta(days=30)).isoformat()
    cases = []
    equipment = None
    cleanup_warning = None

    def record(name, passed, details):
        cases.append(_result(name, passed, details))

    try:
        equipment = equipment_service.add_equipment(
            name=f"Eval Device {tag}",
            category="Evaluation",
            description="Temporary equipment used by the evaluation module.",
            total_quantity=1,
        )
        equipment_name = equipment["equipment_name"]

        # 1. Create a valid booking.
        booking = None
        try:
            booking = booking_service.create_booking(
                test_user, equipment_name, test_date, "09:00", "10:00", confirm=True
            )
            ok = (
                booking is not None
                and booking.get("booking_id", "").startswith("BK")
                and booking.get("status") == "active"
            )
            record(
                DATABASE_CASE_NAMES[0],
                ok,
                f"Created {booking.get('booking_id') if booking else 'nothing'}",
            )
        except Exception as exc:
            record(DATABASE_CASE_NAMES[0], False, f"Error: {exc}")

        # 2. Retrieve it by ID.
        if booking:
            try:
                found = booking_service.get_reservation(booking["booking_id"])
                record(
                    DATABASE_CASE_NAMES[1],
                    found is not None
                    and found.get("booking_id") == booking["booking_id"],
                    f"Retrieved {booking['booking_id']}",
                )
            except Exception as exc:
                record(DATABASE_CASE_NAMES[1], False, f"Error: {exc}")
        else:
            record(
                DATABASE_CASE_NAMES[1],
                False,
                "Skipped because the booking could not be created.",
            )

        # 3. Reject an overlapping booking.
        try:
            booking_service.create_booking(
                test_user, equipment_name, test_date, "09:30", "10:30", confirm=True
            )
            record(
                DATABASE_CASE_NAMES[2],
                False,
                "An overlapping booking was created unexpectedly.",
            )
        except BookingError as exc:
            record(DATABASE_CASE_NAMES[2], True, f"Rejected: {exc}")
        except Exception as exc:
            record(DATABASE_CASE_NAMES[2], False, f"Unexpected error: {exc}")

        # 4. Modify the booking to a free slot.
        if booking:
            try:
                modified = booking_service.modify_booking(
                    booking["booking_id"],
                    user_name=test_user,
                    new_start_time="11:00",
                    new_end_time="12:00",
                    confirm=True,
                )
                ok = (
                    modified is not None
                    and modified.get("start_time") == "11:00"
                    and modified.get("end_time") == "12:00"
                )
                record(
                    DATABASE_CASE_NAMES[3],
                    ok,
                    f"New time: {modified.get('start_time')}-"
                    f"{modified.get('end_time')}",
                )
            except Exception as exc:
                record(DATABASE_CASE_NAMES[3], False, f"Error: {exc}")
        else:
            record(
                DATABASE_CASE_NAMES[3],
                False,
                "Skipped because the booking could not be created.",
            )

        # 5. Reject a modification that overlaps another booking.
        if booking:
            try:
                booking_service.create_booking(
                    test_user,
                    equipment_name,
                    test_date,
                    "13:00",
                    "14:00",
                    confirm=True,
                )
                try:
                    booking_service.modify_booking(
                        booking["booking_id"],
                        user_name=test_user,
                        new_start_time="13:30",
                        new_end_time="14:30",
                        confirm=True,
                    )
                    record(
                        DATABASE_CASE_NAMES[4],
                        False,
                        "A conflicting modification was saved unexpectedly.",
                    )
                except BookingError as exc:
                    record(DATABASE_CASE_NAMES[4], True, f"Rejected: {exc}")
            except Exception as exc:
                record(DATABASE_CASE_NAMES[4], False, f"Setup error: {exc}")
        else:
            record(
                DATABASE_CASE_NAMES[4],
                False,
                "Skipped because the booking could not be created.",
            )

        # 6. Cancel the booking.
        cancelled = None
        if booking:
            try:
                cancelled = booking_service.cancel_booking(
                    booking["booking_id"], user_name=test_user, confirm=True
                )
                record(
                    DATABASE_CASE_NAMES[5],
                    cancelled is not None
                    and cancelled.get("status") == "cancelled",
                    f"Status: {cancelled.get('status') if cancelled else 'None'}",
                )
            except Exception as exc:
                record(DATABASE_CASE_NAMES[5], False, f"Error: {exc}")
        else:
            record(
                DATABASE_CASE_NAMES[5],
                False,
                "Skipped because the booking could not be created.",
            )

        # 7. Reject invalid times.
        try:
            booking_service.create_booking(
                test_user, equipment_name, test_date, "15:00", "14:00", confirm=True
            )
            record(
                DATABASE_CASE_NAMES[6],
                False,
                "A booking with an end time before its start time was saved.",
            )
        except BookingError as exc:
            record(DATABASE_CASE_NAMES[6], True, f"Rejected: {exc}")
        except Exception as exc:
            record(DATABASE_CASE_NAMES[6], False, f"Unexpected error: {exc}")

        # 8. Handle a nonexistent booking ID.
        try:
            missing = booking_service.get_reservation("BK999999")
            modify_rejected = False
            cancel_rejected = False
            try:
                booking_service.modify_booking(
                    "BK999999",
                    user_name=test_user,
                    new_start_time="10:00",
                    new_end_time="11:00",
                    confirm=True,
                )
            except BookingError:
                modify_rejected = True
            try:
                booking_service.cancel_booking(
                    "BK999999", user_name=test_user, confirm=True
                )
            except BookingError:
                cancel_rejected = True

            record(
                DATABASE_CASE_NAMES[7],
                missing is None and modify_rejected and cancel_rejected,
                (
                    f"get={missing}; modify rejected={modify_rejected}; "
                    f"cancel rejected={cancel_rejected}"
                ),
            )
        except Exception as exc:
            record(DATABASE_CASE_NAMES[7], False, f"Error: {exc}")

        # 9. The slot can be booked again after cancellation.
        if cancelled:
            try:
                rebooked = booking_service.create_booking(
                    test_user,
                    equipment_name,
                    test_date,
                    "09:00",
                    "10:00",
                    confirm=True,
                )
                record(
                    DATABASE_CASE_NAMES[8],
                    rebooked is not None and rebooked.get("status") == "active",
                    f"Rebooked as {rebooked.get('booking_id')}",
                )
            except Exception as exc:
                record(DATABASE_CASE_NAMES[8], False, f"Error: {exc}")
        else:
            record(
                DATABASE_CASE_NAMES[8],
                False,
                "Skipped because the booking could not be cancelled.",
            )

    except Exception as exc:
        empty_result["skipped_reason"] = f"Database evaluation setup failed: {exc}"
        return empty_result
    finally:
        # Remove only the temporary records created by this evaluation.
        try:
            mongodb.get_collection("reservations").delete_many(
                {"user_name": test_user}
            )
            if equipment:
                mongodb.get_collection("equipment").delete_many(
                    {"equipment_id": equipment["equipment_id"]}
                )
        except Exception as exc:
            cleanup_warning = f"Cleanup warning: {exc}"

    passed, failed = _summary(cases)
    result = {
        "cases": cases,
        "total": len(cases),
        "passed": passed,
        "failed": failed,
        "success_rate": _percentage(passed, len(cases)),
        "skipped_reason": None,
    }
    if cleanup_warning:
        result["cleanup_warning"] = cleanup_warning
    return result


def run_all_evaluations(include_llm=False, include_database=True):
    """Run the selected evaluation categories and return one report.

    The LLM section is opt-in because it costs API calls. The default
    runs only the deterministic and database tests.
    """
    conflict = run_conflict_evaluation()

    if include_database:
        database = run_database_evaluation()
    else:
        database = {
            "cases": [],
            "total": 0,
            "passed": 0,
            "failed": 0,
            "success_rate": None,
            "skipped_reason": "Database evaluation was not requested.",
        }

    if include_llm:
        llm_result = run_llm_evaluation()
    else:
        llm_result = {
            "intent_cases": [],
            "entity_cases": [],
            "total": 0,
            "passed": 0,
            "failed": 0,
            "intent_accuracy": None,
            "entity_accuracy": None,
            "correct_fields": 0,
            "total_fields": 0,
            "api_calls": 0,
            "skipped_reason": "LLM evaluation was not requested.",
        }

    all_cases = (
        conflict["cases"]
        + database["cases"]
        + llm_result["intent_cases"]
        + llm_result["entity_cases"]
    )
    total_passed, total_failed = _summary(all_cases)

    notes = []
    for name, section in (
        ("Conflict detection", conflict),
        ("Database operations", database),
        ("LLM evaluation", llm_result),
    ):
        if section.get("skipped_reason"):
            notes.append(f"{name}: {section['skipped_reason']}")

    return {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "conflict": conflict,
        "database": database,
        "llm": llm_result,
        "overall": {
            "total_cases": len(all_cases),
            "passed": total_passed,
            "failed": total_failed,
            "success_rate": _percentage(total_passed, len(all_cases)),
        },
        "notes": notes,
    }


def print_summary(report):
    """Print a readable summary for the command line."""
    print("\n=== Evaluation summary ===")
    print(f"Run at: {report['run_at']}")
    print(
        "Conflict detection accuracy: "
        f"{report['conflict']['accuracy']}% "
        f"({report['conflict']['passed']}/{report['conflict']['total']})"
    )
    if report["database"]["success_rate"] is not None:
        print(
            "Database success rate: "
            f"{report['database']['success_rate']}% "
            f"({report['database']['passed']}/{report['database']['total']})"
        )
    else:
        print(
            "Database success rate: not run - "
            f"{report['database'].get('skipped_reason')}"
        )
    llm_result = report["llm"]
    if llm_result["intent_accuracy"] is not None:
        print(
            f"Intent accuracy: {llm_result['intent_accuracy']}% "
            f"({llm_result['passed']}/{llm_result['total']} LLM cases, "
            f"{llm_result.get('api_calls', 0)} API calls)"
        )
        print(f"Entity extraction accuracy: {llm_result['entity_accuracy']}%")
    else:
        print(
            "LLM evaluation: not run - "
            f"{llm_result.get('skipped_reason')}"
        )
    overall = report["overall"]
    print(
        f"Overall (executed cases): {overall['passed']}/"
        f"{overall['total_cases']} passed ({overall['success_rate']}%)"
    )
    for note in report.get("notes", []):
        print(f"NOTE: {note}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the booking assistant evaluations."
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Also run the Groq intent/entity cases (uses API calls).",
    )
    parser.add_argument(
        "--no-database",
        action="store_true",
        help="Skip the MongoDB operations tests.",
    )
    args = parser.parse_args()

    report = run_all_evaluations(
        include_llm=args.llm,
        include_database=not args.no_database,
    )
    print_summary(report)
    print("\nFull JSON report:")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
