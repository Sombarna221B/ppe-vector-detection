import sys
from pathlib import Path
import csv

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))

from app.vector_store import add_violation_to_vector_db, get_total_violations_in_vector_db

LOG_FILE = BASE_DIR / "logs" / "violations.csv"


def main():
    if not LOG_FILE.exists():
        print("No violations.csv found.")
        print("First run detection and create some violations.")
        return

    indexed_count = 0
    skipped_count = 0

    with open(LOG_FILE, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            violation_id = row.get("id")
            image_path = row.get("image_path")

            if not violation_id or not image_path:
                print("Skipping invalid row:", row)
                skipped_count += 1
                continue

            image_path_obj = Path(image_path)

            if not image_path_obj.exists():
                print("Image missing:", image_path)
                skipped_count += 1
                continue

            metadata = {
                "id": violation_id,
                "timestamp": row.get("timestamp", ""),
                "status": row.get("status", ""),
                "primary_missing": row.get("primary_missing", ""),
                "secondary_missing": row.get("secondary_missing", ""),
                "image_path": str(image_path_obj)
            }

            try:
                add_violation_to_vector_db(
                    violation_id=violation_id,
                    image_path=str(image_path_obj),
                    metadata=metadata
                )

                print("Indexed:", violation_id)
                indexed_count += 1

            except Exception as e:
                print("Failed to index:", violation_id)
                print("Error:", e)
                skipped_count += 1

    print("\nIndexing completed.")
    print("Indexed:", indexed_count)
    print("Skipped:", skipped_count)
    print("Total in ChromaDB:", get_total_violations_in_vector_db())


if __name__ == "__main__":
    main()