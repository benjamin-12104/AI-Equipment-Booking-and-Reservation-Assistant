"""Application settings loaded from the .env file.

All secrets live in .env. Nothing is hardcoded here.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load the .env file from the project root, regardless of the working directory.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
DATABASE_NAME = os.getenv("DATABASE_NAME", "equipment_booking_db").strip()

# All dates and times are interpreted in this timezone.
APP_TIMEZONE = os.getenv("APP_TIMEZONE", "UTC").strip()

# Small chatbot settings.
MAX_TOOL_ROUNDS = 4
HISTORY_LIMIT = 10


def missing_settings():
    """Return a list of required settings that are still empty."""
    missing = []
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if not MONGODB_URI:
        missing.append("MONGODB_URI")
    return missing
