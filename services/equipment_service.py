"""Equipment database operations.

Keep this file simple: it only handles finding, listing and adding
equipment. Availability (which depends on reservations) lives in
booking_service.py.
"""

import re
from datetime import datetime, timezone

from database import mongodb


def normalize_name(name):
    """Lowercase and clean an equipment name for comparisons."""
    return " ".join(str(name or "").lower().split())


def names_match(first, second):
    """Check whether two equipment names are probably the same item.

    This lets users type 'camera' for 'DSLR Camera', or 'laptops' for
    'Laptop' without needing an exact match.
    """
    a = normalize_name(first)
    b = normalize_name(second)
    if not a or not b:
        return False
    if a == b:
        return True

    # Ignore a simple plural "s".
    a_single = a[:-1] if a.endswith("s") else a
    b_single = b[:-1] if b.endswith("s") else b
    if a_single == b_single:
        return True

    # Allow partial names, but avoid matching very short words.
    if len(a) >= 3 and a in b:
        return True
    if len(b) >= 4 and b in a:
        return True
    return False


def get_all_equipment():
    """Return all equipment sorted by equipment_id."""
    collection = mongodb.get_collection("equipment")
    return list(collection.find({}).sort("equipment_id", 1))


def get_equipment_by_id(equipment_id):
    """Find one equipment record by its equipment_id."""
    collection = mongodb.get_collection("equipment")
    return collection.find_one({"equipment_id": equipment_id})


def find_equipment(name):
    """Find equipment by a user-friendly name.

    An exact (case-insensitive) match wins. Otherwise the first partial
    match is returned.
    """
    if not isinstance(name, str) or not name.strip():
        return None

    equipment = get_all_equipment()

    for item in equipment:
        if normalize_name(item.get("equipment_name")) == normalize_name(name):
            return item

    matches = [
        item for item in equipment if names_match(name, item.get("equipment_name"))
    ]
    if not matches:
        return None

    # Prefer the shortest matching name (e.g. "Camera" over "DSLR Camera").
    matches.sort(key=lambda item: len(item.get("equipment_name", "")))
    return matches[0]


def get_all_equipment_names():
    """Return a list of equipment names for error messages."""
    return [item.get("equipment_name", "") for item in get_all_equipment()]


def get_categories():
    """Return the unique equipment categories."""
    categories = {
        item.get("category", "Other")
        for item in get_all_equipment()
        if item.get("category")
    }
    return sorted(categories)


def generate_equipment_id():
    """Create the next equipment ID, for example EQ008."""
    collection = mongodb.get_collection("equipment")
    latest = collection.find_one(
        {"equipment_id": {"$regex": "^EQ[0-9]+$"}},
        sort=[("equipment_id", -1)],
    )
    if not latest:
        return "EQ001"
    number = int(re.sub(r"[^0-9]", "", latest["equipment_id"]))
    return f"EQ{number + 1:03d}"


def add_equipment(name, category, description="", total_quantity=1):
    """Add a new equipment record after basic validation."""
    name = " ".join(str(name or "").split())
    category = " ".join(str(category or "").split()) or "Other"
    description = str(description or "").strip()

    if len(name) < 2:
        raise ValueError("The equipment name must be at least 2 characters.")

    try:
        quantity = int(total_quantity)
    except (TypeError, ValueError):
        raise ValueError("Total quantity must be a whole number.")

    if quantity < 1:
        raise ValueError("Total quantity must be at least 1.")
    if quantity > 100:
        raise ValueError("Total quantity looks too large (maximum 100).")

    # Do not add the same equipment twice.
    for item in get_all_equipment():
        if names_match(name, item.get("equipment_name")):
            raise ValueError(f"'{item.get('equipment_name')}' already exists.")

    collection = mongodb.get_collection("equipment")

    # Try a few times in case two users add equipment at the same moment.
    for _ in range(3):
        document = {
            "equipment_id": generate_equipment_id(),
            "equipment_name": name,
            "category": category,
            "description": description,
            "total_quantity": quantity,
            "available": True,
            "status": "available",
            "created_at": datetime.now(timezone.utc),
        }
        try:
            collection.insert_one(document)
            return document
        except Exception as exc:
            if "duplicate" not in str(exc).lower():
                raise
    raise RuntimeError("Could not create a unique equipment ID. Please try again.")


def serialize_equipment(equipment, available_units=None):
    """Convert an equipment document into simple display data."""
    if not equipment:
        return None
    data = {
        "equipment_id": equipment.get("equipment_id", ""),
        "equipment_name": equipment.get("equipment_name", ""),
        "category": equipment.get("category", ""),
        "description": equipment.get("description", ""),
        "total_quantity": equipment.get("total_quantity", 1),
        "available": equipment.get("available", True),
        "status": equipment.get("status", "available"),
    }
    if available_units is not None:
        data["available_units"] = available_units
    return data
