"""MongoDB Atlas connection helper.

The connection is created once and reused. Database collections are
requested through get_collection() so the rest of the project never has
to know how the connection is built.
"""

from pymongo import ASCENDING, MongoClient

from config import settings

_client = None


def get_client():
    """Create (or return) the MongoDB client."""
    global _client
    if _client is None:
        if not settings.MONGODB_URI:
            raise RuntimeError(
                "MONGODB_URI is not set. Copy .env.example to .env and add "
                "your MongoDB Atlas connection string."
            )
        _client = MongoClient(
            settings.MONGODB_URI,
            serverSelectionTimeoutMS=8000,
        )
    return _client


def get_database():
    """Return the application database."""
    return get_client()[settings.DATABASE_NAME]


def get_collection(name):
    """Return one collection from the application database."""
    return get_database()[name]


def ping_database():
    """Check the connection. Returns (ok, message)."""
    try:
        get_client().admin.command("ping")
        return True, "Connected to MongoDB Atlas"
    except Exception as exc:
        return False, f"MongoDB connection failed: {exc}"


def create_indexes():
    """Create the indexes used by the application.

    booking_id has a unique index, which also protects us from creating
    two reservations with the same ID.
    """
    equipment = get_collection("equipment")
    equipment.create_index([("equipment_id", ASCENDING)], unique=True)

    reservations = get_collection("reservations")
    reservations.create_index([("booking_id", ASCENDING)], unique=True)
    reservations.create_index(
        [("equipment_id", ASCENDING), ("booking_date", ASCENDING), ("status", ASCENDING)]
    )
    reservations.create_index([("user_name", ASCENDING)])
