"""
Retrain weapon detector (knife + pistol) from scratch.
Uses the existing data/weapon-detection dataset.

Usage:
    venv\Scripts\python.exe train_weapon_model.py
"""

import shutil
from pathlib import Path
from ultralytics import YOLO

DATA_YAML  = "data/weapon-detection/data.yaml"
OUTPUT_DIR = "models/runs"
FINAL_PATH = "models/weapon_detector.pt"


def main():
    print("Training weapon detector (knife + pistol)...")
    print(f"Data: {DATA_YAML}")

    model = YOLO("yolov8s.pt")  # yolov8s — bigger than n, much better accuracy

    model.train(
        data=DATA_YAML,
        epochs=80,
        patience=15,        # give it more time to improve
        imgsz=640,
        batch=8,
        lr0=0.005,          # lower LR — more stable convergence
        warmup_epochs=5,
        mosaic=1.0,
        mixup=0.1,
        name="weapon_detector_v4",
        project=OUTPUT_DIR,
        exist_ok=False,
        verbose=True,
    )

    best = Path(OUTPUT_DIR) / "weapon_detector_v4" / "weights" / "best.pt"
    if best.exists():
        shutil.copy2(best, FINAL_PATH)
        print(f"\nDone — model saved to {FINAL_PATH}")
        print("Restart main.py to use the new model.")
    else:
        print(f"WARNING: best.pt not found at {best}")


if __name__ == "__main__":
    main()
