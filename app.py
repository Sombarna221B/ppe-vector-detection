from flask import Flask, render_template, request, redirect, url_for, Response
from pathlib import Path
import csv
import os
import cv2
import time

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
LOG_FILE = BASE_DIR / "logs" / "violations.csv"
VIOLATION_DIR = BASE_DIR / "static" / "violations"


def load_violations():
    violations = []

    if not LOG_FILE.exists():
        return violations

    with open(LOG_FILE, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            image_path = row.get("image_path", "")
            image_name = os.path.basename(image_path)

            row["image_url"] = f"/static/violations/{image_name}"
            violations.append(row)

    violations.reverse()
    return violations


@app.route("/")
def dashboard():
    violations = load_violations()

    total = len(violations)
    helmet_missing = 0
    boot_missing = 0
    ifr_missing = 0

    for v in violations:
        missing = v.get("primary_missing", "").lower()

        if "helmet" in missing:
            helmet_missing += 1

        if "safety_boot" in missing:
            boot_missing += 1

        if "ifr_suit" in missing:
            ifr_missing += 1

    latest = violations[0] if violations else None

    return render_template(
        "index.html",
        total=total,
        helmet_missing=helmet_missing,
        boot_missing=boot_missing,
        ifr_missing=ifr_missing,
        latest=latest
    )


@app.route("/violations")
def violations():
    violations = load_violations()
    return render_template("violations.html", violations=violations)


def simple_csv_search(query):
    query = query.lower().strip()
    violations = load_violations()
    results = []

    # make search words easier
    if "boot" in query or "shoe" in query:
        query = query + " safety_boot"

    if "ifr" in query or "suit" in query:
        query = query + " ifr_suit"

    if "helmet" in query or "head" in query:
        query = query + " helmet"

    for v in violations:
        primary_missing = v.get("primary_missing", "").lower()
        secondary_missing = v.get("secondary_missing", "").lower()
        status = v.get("status", "").lower()
        timestamp = v.get("timestamp", "").lower()

        searchable_text = f"{primary_missing} {secondary_missing} {status} {timestamp}"

        score = 0

        if "helmet" in query and "helmet" in primary_missing:
            score += 10

        if "safety_boot" in query and "safety_boot" in primary_missing:
            score += 10

        if "ifr_suit" in query and "ifr_suit" in primary_missing:
            score += 10

        if "unsafe" in query and status == "unsafe":
            score += 5

        for word in query.split():
            if word in searchable_text:
                score += 1

        if score > 0:
            result = {
                "id": v.get("id", ""),
                "timestamp": v.get("timestamp", ""),
                "status": v.get("status", ""),
                "primary_missing": v.get("primary_missing", ""),
                "secondary_missing": v.get("secondary_missing", ""),
                "image_url": v.get("image_url", ""),
                "distance": "CSV match",
                "document": "Matched from violation CSV",
                "source": "CSV"
            }

            results.append((score, result))

    results.sort(key=lambda x: x[0], reverse=True)

    return [r[1] for r in results]


@app.route("/search", methods=["GET", "POST"])
def search():
    results_data = []
    query = ""

    if request.method == "POST":
        query = request.form.get("query", "").strip()

        if query:
            # First: strong CSV search
            results_data = simple_csv_search(query)

            # Second: ChromaDB search if CSV gives no result
            if len(results_data) == 0:
                try:
                    from app.vector_store import search_violations

                    results = search_violations(query, n_results=6)

                    ids = results.get("ids", [[]])[0]
                    documents = results.get("documents", [[]])[0]
                    metadatas = results.get("metadatas", [[]])[0]
                    distances = results.get("distances", [[]])[0]

                    for i, violation_id in enumerate(ids):
                        metadata = metadatas[i] if i < len(metadatas) else {}
                        image_path = metadata.get("image_path", "")
                        image_name = os.path.basename(image_path)

                        results_data.append({
                            "id": violation_id,
                            "document": documents[i] if i < len(documents) else "",
                            "distance": round(distances[i], 4) if i < len(distances) else "N/A",
                            "timestamp": metadata.get("timestamp", ""),
                            "status": metadata.get("status", ""),
                            "primary_missing": metadata.get("primary_missing", ""),
                            "secondary_missing": metadata.get("secondary_missing", ""),
                            "image_url": f"/static/violations/{image_name}",
                            "source": "ChromaDB"
                        })

                except Exception as e:
                    results_data.append({
                        "error": str(e)
                    })

    return render_template(
        "search.html",
        query=query,
        results=results_data
    )

@app.route("/clear-violations", methods=["POST"])
def clear_violations():
    deleted_images = 0

    if VIOLATION_DIR.exists():
        for file in VIOLATION_DIR.glob("*"):
            if file.is_file():
                file.unlink()
                deleted_images += 1

    if LOG_FILE.exists():
        LOG_FILE.unlink()

    print(f"Cleared violations. Images deleted: {deleted_images}")

    return redirect(url_for("dashboard"))


@app.route("/clear-chroma", methods=["POST"])
def clear_chroma():
    try:
        from app.vector_store import clear_vector_db

        deleted_count = clear_vector_db()
        print(f"Cleared ChromaDB records: {deleted_count}")

    except Exception as e:
        print("Failed to clear ChromaDB:", e)

    return redirect(url_for("dashboard"))


@app.route("/reindex-chroma", methods=["POST"])
def reindex_chroma():
    if not LOG_FILE.exists():
        print("No violations.csv found. Nothing to index.")
        return redirect(url_for("dashboard"))

    try:
        from app.vector_store import add_violation_to_vector_db

        indexed_count = 0
        skipped_count = 0

        with open(LOG_FILE, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:
                violation_id = row.get("id", "")
                image_path = row.get("image_path", "")

                if not violation_id or not image_path:
                    skipped_count += 1
                    continue

                image_path_obj = Path(image_path)

                if not image_path_obj.exists():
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

                add_violation_to_vector_db(
                    violation_id=violation_id,
                    image_path=str(image_path_obj),
                    metadata=metadata
                )

                indexed_count += 1

        print(f"Re-index completed. Indexed: {indexed_count}, Skipped: {skipped_count}")

    except Exception as e:
        print("Re-index failed:", e)

    return redirect(url_for("dashboard"))

def generate_live_frames():
    """
    Browser live stream.
    Uses the same detection logic from scripts/run_detection.py.
    Do not run scripts/run_detection.py at the same time.
    """

    from scripts.run_detection import (
        final_model,
        construction_model,
        FINAL_CLASSES,
        CONSTRUCTION_CLASSES,
        extract_detections,
        get_best_boot_detections,
        check_primary_ppe_for_person,
        draw_person_status,
        draw_clean_detection_boxes,
        is_valid_person_box,
        expand_ifr_box_to_worker_box
    )

    from app.logger import log_violation

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    print("Trying to open webcam from Flask live page...")

    frame_count = 0
    last_log_frame = -100

    if not cap.isOpened():
        print("Could not open webcam for live frontend stream.")
        return
    
    print("Webcam opened successfully for live frontend stream.")
    
    while True:
        success, frame = cap.read()

        if not success:
            break

        frame_count += 1
        if frame_count % 2 != 0:
            continue

        final_results = final_model.predict(
            source=frame,
            conf=0.15,
            imgsz=480,
            verbose=False
        )

        construction_results = construction_model.predict(
            source=frame,
            conf=0.08,
            imgsz=480,
            verbose=False
        )

        final_result = final_results[0]
        construction_result = construction_results[0]

        annotated_frame = frame.copy()

        final_allowed = {
            "person",
            "helmet",
            "no_helmet",
            "ifr_suit",
            "no_ifr_suit",
            "safety_boot"
        }

        construction_allowed = {
            "person",
            "helmet",
            "no_helmet",
            "safety_boot",
            "gloves",
            "goggles"
        }

        final_detections = extract_detections(
            final_result,
            FINAL_CLASSES,
            allowed_classes=final_allowed
        )

        construction_detections = extract_detections(
            construction_result,
            CONSTRUCTION_CLASSES,
            allowed_classes=construction_allowed
        )

        best_boot_detections = get_best_boot_detections(
            final_detections,
            construction_detections
        )

        final_without_boots = [
            det for det in final_detections
            if det["class_name"] != "safety_boot"
        ]

        construction_without_boots = [
            det for det in construction_detections
            if det["class_name"] != "safety_boot"
        ]

        combined_detections = (
            final_without_boots
            + construction_without_boots
            + best_boot_detections
        )

        person_boxes = []

        for det in final_detections:
            if det["class_name"] == "person" and det["confidence"] >= 0.30:
                if is_valid_person_box(det["box"], frame.shape):
                    person_boxes.append(det["box"])

        if len(person_boxes) == 0:
            for det in final_detections:
                if det["class_name"] == "ifr_suit" and det["confidence"] >= 0.20:
                    expanded_box = expand_ifr_box_to_worker_box(det["box"], frame.shape)

                    if is_valid_person_box(expanded_box, frame.shape):
                        person_boxes.append(expanded_box)

        try:
            draw_clean_detection_boxes(
                annotated_frame,
                combined_detections,
                person_boxes
            )
        except TypeError:
            draw_clean_detection_boxes(
                annotated_frame,
                combined_detections
            )

        for person_box in person_boxes:
            (
                status,
                _ppe_status,
                _primary_worn,
                primary_missing,
                secondary_worn,
                secondary_missing
            ) = check_primary_ppe_for_person(person_box, combined_detections)

            draw_person_status(
                annotated_frame,
                person_box,
                status,
                primary_missing,
                secondary_worn
            )

            if status == "UNSAFE":
                if frame_count - last_log_frame >= 150:
                    compliance_result = {
                        "status": status,
                        "primary_missing": primary_missing,
                        "secondary_missing": secondary_missing,
                        "secondary_worn": secondary_worn
                    }

                    try:
                        log_violation(annotated_frame, compliance_result)
                        last_log_frame = frame_count
                    except Exception as e:
                        print("Live violation logging failed:", e)

        ret, buffer = cv2.imencode(".jpg", annotated_frame)

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

        time.sleep(0.03)

    cap.release()

@app.route("/live")
def live():
    return render_template("live.html")


@app.route("/video_feed")
def video_feed():
    print("VIDEO_FEED route called")
    return Response(
        generate_live_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

if __name__ == "__main__":
    app.run(debug=True, threaded=True, use_reloader=False)