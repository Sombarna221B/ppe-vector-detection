import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))

from ultralytics import YOLO
import cv2
from app.logger import log_violation

FINAL_MODEL_PATH = BASE_DIR / "models" / "final_ppe_8class_best.pt"
CONSTRUCTION_MODEL_PATH = BASE_DIR / "models" / "construction_ppe_best_30epochs.pt"

final_model = YOLO(str(FINAL_MODEL_PATH))
construction_model = YOLO(str(CONSTRUCTION_MODEL_PATH))

FINAL_CLASSES = {
    0: "person",
    1: "helmet",
    2: "no_helmet",
    3: "ifr_suit",
    4: "no_ifr_suit",
    5: "safety_boot",
    6: "gloves",
    7: "goggles"
}

CONSTRUCTION_CLASSES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "safety_boot",
    4: "goggles",
    5: "none",
    6: "person",
    7: "no_helmet",
    8: "no_goggles",
    9: "no_gloves",
    10: "no_boots"
}

def overlap_ratio(region_box, item_box):
    """
    Calculates how much of item_box lies inside region_box.
    Box format: [x1, y1, x2, y2]
    """
    x1 = max(region_box[0], item_box[0])
    y1 = max(region_box[1], item_box[1])
    x2 = min(region_box[2], item_box[2])
    y2 = min(region_box[3], item_box[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    item_area = max(
        1,
        (item_box[2] - item_box[0]) * (item_box[3] - item_box[1])
    )

    return intersection / item_area

def box_center_inside(region_box, item_box):
    """
    Checks whether the center of item_box lies inside region_box.
    Useful for small objects like boots.
    """
    rx1, ry1, rx2, ry2 = region_box
    ix1, iy1, ix2, iy2 = item_box

    cx = (ix1 + ix2) / 2
    cy = (iy1 + iy2) / 2

    return rx1 <= cx <= rx2 and ry1 <= cy <= ry2

def get_box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)

def is_valid_person_box(box, frame_shape):
    """
    Rejects false person/worker boxes from blank screen, bed, curtain, wall, or background.
    """
    frame_h, frame_w = frame_shape[:2]
    frame_area = frame_w * frame_h

    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1
    box_area = get_box_area(box)

    if box_area <= 0:
        return False

    area_ratio = box_area / frame_area

    if area_ratio < 0.025:
        return False

    if area_ratio > 0.55:
        return False

    if box_w > 1.25 * box_h:
        return False

    return True

def expand_ifr_box_to_worker_box(ifr_box, frame_shape):
    """
    IFR suit box usually covers body only.
    Expand upward so helmet/head region is included.
    """
    frame_h, frame_w = frame_shape[:2]

    x1, y1, x2, y2 = ifr_box
    w = x2 - x1
    h = y2 - y1

    new_x1 = max(0, x1 - 0.10 * w)
    new_y1 = max(0, y1 - 0.35 * h)
    new_x2 = min(frame_w, x2 + 0.10 * w)
    new_y2 = min(frame_h, y2 + 0.05 * h)

    return [new_x1, new_y1, new_x2, new_y2]

def get_person_regions(person_box):
    """
    Divides person box into rough body regions.
    Foot region is enlarged to improve safety boot matching.
    """
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    w = x2 - x1

    head_region = [
        x1 - 0.05 * w,
        y1,
        x2 + 0.05 * w,
        y1 + 0.32 * h
    ]

    upper_body_region = [
        x1 - 0.08 * w,
        y1 + 0.15 * h,
        x2 + 0.08 * w,
        y1 + 0.78 * h
    ]

    hand_region = [
        x1 - 0.18 * w,
        y1 + 0.25 * h,
        x2 + 0.18 * w,
        y1 + 0.85 * h
    ]

    foot_region = [
        x1 - 0.18 * w,
        y1 + 0.52 * h,
        x2 + 0.18 * w,
        y2 + 0.08 * h
    ]

    return head_region, upper_body_region, hand_region, foot_region

def extract_detections(result, class_map, allowed_classes=None):
    """
    Converts YOLO result into list of detection dictionaries.
    """
    detections = []

    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        cls_name = class_map.get(cls_id, "unknown")

        if allowed_classes is not None and cls_name not in allowed_classes:
            continue

        detections.append({
            "class_id": cls_id,
            "class_name": cls_name,
            "confidence": conf,
            "box": [x1, y1, x2, y2]
        })

    return detections

def get_best_boot_detections(final_detections, construction_detections):
    """
    Selects better safety_boot detections from both models.

    Rule:
    - Prefer construction model boot detections because it performed better.
    - But if final model boot confidence is much higher, use final model boots.
    """

    final_boots = [
        det for det in final_detections
        if det["class_name"] == "safety_boot"
    ]

    construction_boots = [
        det for det in construction_detections
        if det["class_name"] == "safety_boot"
    ]

    if construction_boots and not final_boots:
        return construction_boots

    if final_boots and not construction_boots:
        return final_boots

    if not construction_boots and not final_boots:
        return []

    best_final_conf = max(det["confidence"] for det in final_boots)
    best_construction_conf = max(det["confidence"] for det in construction_boots)

    if best_final_conf > best_construction_conf + 0.20:
        return final_boots
    else:
        return construction_boots

def check_primary_ppe_for_person(person_box, detections):
    """
    Primary safety rule:
    SAFE only if helmet + IFR suit + safety boots are detected.

    Secondary items:
    gloves and goggles are shown but do not decide SAFE/UNSAFE.
    """

    head_region, upper_body_region, hand_region, foot_region = get_person_regions(person_box)

    ppe_status = {
        "helmet": False,
        "ifr_suit": False,
        "safety_boot": False,
        "gloves": False,
        "goggles": False
    }

    direct_no_status = {
        "no_helmet": False,
        "no_ifr_suit": False
    }

    for det in detections:
        cls_name = det["class_name"]
        box = det["box"]

        if cls_name == "helmet":
            if (
                overlap_ratio(head_region, box) > 0.04
                or overlap_ratio(person_box, box) > 0.03
                or box_center_inside(head_region, box)
                or box_center_inside(person_box, box)
            ):
                ppe_status["helmet"] = True

        if cls_name == "no_helmet":
            if det["confidence"] >= 0.35:
                if overlap_ratio(head_region, box) > 0.08 or box_center_inside(head_region, box):
                    direct_no_status["no_helmet"] = True

        if cls_name == "ifr_suit":
            if overlap_ratio(upper_body_region, box) > 0.08 or box_center_inside(upper_body_region, box):
                ppe_status["ifr_suit"] = True

        if cls_name == "no_ifr_suit":
            if overlap_ratio(upper_body_region, box) > 0.08 or box_center_inside(upper_body_region, box):
                direct_no_status["no_ifr_suit"] = True

        if cls_name == "safety_boot":
            if overlap_ratio(foot_region, box) > 0.03 or box_center_inside(foot_region, box):
                ppe_status["safety_boot"] = True

        if cls_name == "gloves":
            if overlap_ratio(hand_region, box) > 0.03 or box_center_inside(hand_region, box):
                ppe_status["gloves"] = True

        if cls_name == "goggles":
            if overlap_ratio(head_region, box) > 0.03 or box_center_inside(head_region, box):
                ppe_status["goggles"] = True

    if direct_no_status["no_helmet"] and not ppe_status["helmet"]:
       ppe_status["helmet"] = False
    if direct_no_status["no_ifr_suit"] and not ppe_status["ifr_suit"]:
       ppe_status["ifr_suit"] = False


    primary_items = ["helmet", "ifr_suit", "safety_boot"]
    secondary_items = ["gloves", "goggles"]

    primary_worn = [item for item in primary_items if ppe_status[item]]
    primary_missing = [item for item in primary_items if not ppe_status[item]]

    secondary_worn = [item for item in secondary_items if ppe_status[item]]
    secondary_missing = [item for item in secondary_items if not ppe_status[item]]

    if len(primary_missing) == 0:
        status = "SAFE"
    else:
        status = "UNSAFE"

    return status, ppe_status, primary_worn, primary_missing, secondary_worn, secondary_missing

def is_detection_near_any_person(det_box, person_boxes):
    """
    Draw PPE box only if it belongs near a detected worker/person region.
    This hides false positives like gloves detected in the background.
    """
    for person_box in person_boxes:
        if (
            overlap_ratio(person_box, det_box) > 0.01
            or box_center_inside(person_box, det_box)
        ):
            return True

    return False

def draw_clean_detection_boxes(frame, detections, person_boxes):
    """
    Draws important PPE boxes manually.
    Person box is skipped because person status box is drawn separately.
    """

    color_map = {
        "helmet": (0, 255, 0),
        "no_helmet": (0, 0, 255),
        "ifr_suit": (0, 255, 0),
        "no_ifr_suit": (0, 0, 255),
        "safety_boot": (255, 255, 0),
        "gloves": (255, 255, 0),
        "goggles": (255, 255, 0)
    }

    for det in detections:
        cls_name = det["class_name"]

        ppe_visual_classes = [
        "helmet",
        "no_helmet",
        "ifr_suit",
        "no_ifr_suit",
        "safety_boot",
        "gloves",
        "goggles"
       ]
        
        if cls_name in ppe_visual_classes:
            if not is_detection_near_any_person(det["box"], person_boxes):
                continue

        if cls_name == "person":
            continue

        if cls_name not in color_map:
            continue

        x1, y1, x2, y2 = map(int, det["box"])
        conf = det["confidence"]
        color = color_map[cls_name]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = f"{cls_name} {conf:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

def draw_person_status(frame, person_box, status, primary_missing, secondary_worn):
    """
    Draws final SAFE/UNSAFE status on the person box.
    """
    x1, y1, x2, y2 = map(int, person_box)

    if status == "SAFE":
        color = (0, 255, 0)
        status_text = "SAFE"
    else:
        color = (0, 0, 255)
        status_text = "UNSAFE"

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        3
    )

    cv2.putText(
        frame,
        status_text,
        (x1, max(30, y1 - 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    if status == "UNSAFE" and primary_missing:
        missing_text = "Missing: " + ", ".join(primary_missing)

        cv2.putText(
            frame,
            missing_text,
            (x1, min(y2 + 25, frame.shape[0] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    if secondary_worn:
        secondary_text = "Extra: " + ", ".join(secondary_worn)

        cv2.putText(
            frame,
            secondary_text,
            (x1, min(y2 + 50, frame.shape[0] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1
        )

def run_webcam():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Could not open webcam. Try changing camera index from 0 to 1.")
        return

    print("Dual-model PPE detection started.")
    print("Primary safety rule: Helmet + IFR Suit + Safety Boots required.")
    print("Press 'q' to quit.")

    frame_count = 0
    last_log_frame = -100

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to read frame.")
            break

        frame_count += 1
    
        final_results = final_model.predict(
            source=frame,
            conf=0.15,
            imgsz=640,
            verbose=False
        )

        construction_results = construction_model.predict(
            source=frame,
            conf=0.08,
            imgsz=640,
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
                    
        # If final person is missed, use IFR suit box as worker region,
        # # but expand it upward so helmet/head is included.
        if len(person_boxes) == 0:
            for det in final_detections:
                if det["class_name"] == "ifr_suit" and det["confidence"] >= 0.20:
                    expanded_box = expand_ifr_box_to_worker_box(det["box"], frame.shape)
                    
                    if is_valid_person_box(expanded_box, frame.shape):
                        person_boxes.append(expanded_box)

        draw_clean_detection_boxes(annotated_frame, combined_detections, person_boxes)

        for person_box in person_boxes:
            (
                status,
                ppe_status,
                primary_worn,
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
                if frame_count - last_log_frame >= 90:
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
                        print("Violation logging failed:", e)
        
        cv2.imshow("Dual Model PPE Detection - Clean View", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()