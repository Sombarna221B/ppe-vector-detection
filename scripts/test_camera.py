from ultralytics import YOLO
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "final_ppe_8class_best.pt"

model = YOLO(str(MODEL_PATH))

# For Windows, CAP_DSHOW usually opens webcam faster
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Could not open webcam. Try changing camera index 0 to 1.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame.")
        break

    results = model.predict(
        source=frame,
        conf=0.10,
        imgsz=640,
        verbose=False
    )

    annotated_frame = results[0].plot()

    cv2.imshow("PPE Webcam Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()