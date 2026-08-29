from ultralytics import YOLO
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

TEST_IMAGE = BASE_DIR / "test_samples" / "ppe_test3.jpg"

models = {
    "old_merged": BASE_DIR / "models" / "old_merged_best.pt",
    "construction_ppe": BASE_DIR / "models" / "construction_ppe_best_30epochs.pt",
    "final_8class": BASE_DIR / "models" / "final_ppe_8class_best.pt",
}

for name, model_path in models.items():
    print(f"\nRunning model: {name}")

    model = YOLO(str(model_path))

    model.predict(
        source=str(TEST_IMAGE),
        conf=0.10,
        imgsz=640,
        save=True,
        project=str(BASE_DIR / "outputs"),
        name=f"test_{name}",
        exist_ok=True
    )

print("\nAll model tests completed.")
print("Check the outputs folder.")