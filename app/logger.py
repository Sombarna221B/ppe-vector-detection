import csv
import cv2
from pathlib import Path
from datetime import datetime
import uuid

BASE_DIR = Path(__file__).resolve().parents[1]

VIOLATION_DIR = BASE_DIR / "static" / "violations"
LOG_FILE = BASE_DIR / "logs" / "violations.csv"

VIOLATION_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

def init_log_file():
    if not LOG_FILE.exists():
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id",
                "timestamp",
                "status",
                "primary_missing",
                "secondary_missing",
                "image_path"
            ])

def log_violation(frame, compliance_result):
    init_log_file()

    violation_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    image_name = f"violation_{violation_id}.jpg"
    image_path = VIOLATION_DIR / image_name

    cv2.imwrite(str(image_path), frame)

    primary_missing = ", ".join(compliance_result.get("primary_missing", []))
    secondary_missing = ", ".join(compliance_result.get("secondary_missing", []))

    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            violation_id,
            timestamp,
            compliance_result.get("status", ""),
            primary_missing,
            secondary_missing,
            str(image_path)
        ])

    print(f"Violation saved: {violation_id}")

    return {
        "id": violation_id,
        "timestamp": timestamp,
        "status": compliance_result.get("status", ""),
        "primary_missing": primary_missing,
        "secondary_missing": secondary_missing,
        "image_path": str(image_path)
    }