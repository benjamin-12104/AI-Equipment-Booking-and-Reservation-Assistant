"""Insert the sample equipment used by the project.

Run this once after configuring .env:

    python -m database.seed_data
"""

from datetime import datetime, timezone

from database import mongodb

SAMPLE_EQUIPMENT = [
    {
        "equipment_id": "EQ001",
        "equipment_name": "Projector",
        "category": "Display",
        "description": "Full HD projector for presentations.",
        "total_quantity": 2,
    },
    {
        "equipment_id": "EQ002",
        "equipment_name": "Laptop",
        "category": "Computer",
        "description": "14-inch laptop with presentation software.",
        "total_quantity": 3,
    },
    {
        "equipment_id": "EQ003",
        "equipment_name": "DSLR Camera",
        "category": "Camera",
        "description": "DSLR camera with a standard zoom lens.",
        "total_quantity": 1,
    },
    {
        "equipment_id": "EQ004",
        "equipment_name": "Microphone",
        "category": "Audio",
        "description": "Wireless microphone for events and recordings.",
        "total_quantity": 2,
    },
    {
        "equipment_id": "EQ005",
        "equipment_name": "Tripod",
        "category": "Camera",
        "description": "Adjustable tripod for cameras and microphones.",
        "total_quantity": 2,
    },
    {
        "equipment_id": "EQ006",
        "equipment_name": "Speaker",
        "category": "Audio",
        "description": "Portable Bluetooth speaker.",
        "total_quantity": 1,
    },
    {
        "equipment_id": "EQ007",
        "equipment_name": "Monitor",
        "category": "Display",
        "description": "24-inch external monitor.",
        "total_quantity": 2,
    },
]


def seed_equipment():
    """Add missing sample equipment. Existing records are left unchanged."""
    collection = mongodb.get_collection("equipment")
    inserted = 0
    skipped = 0

    for item in SAMPLE_EQUIPMENT:
        existing = collection.find_one({"equipment_id": item["equipment_id"]})
        if existing:
            skipped += 1
            continue

        document = {
            **item,
            "available": True,
            "status": "available",
            "created_at": datetime.now(timezone.utc),
        }
        collection.insert_one(document)
        inserted += 1

    return {"inserted": inserted, "skipped": skipped}


def main():
    try:
        print("Connecting to MongoDB and creating indexes...")
        mongodb.create_indexes()
        result = seed_equipment()
    except Exception as exc:
        print(f"Could not seed the database: {exc}")
        print(
            "Check that MONGODB_URI in .env is correct and that your IP "
            "address is allowed in MongoDB Atlas."
        )
        raise SystemExit(1)

    print(f"Inserted {result['inserted']} equipment records.")
    print(f"Skipped {result['skipped']} existing records.")
    print("Done.")


if __name__ == "__main__":
    main()
