"""
Retrain weapon detector (knife + pistol) from scratch.
Uses the existing data/weapon-detection dataset.

Usage:
    venv\Scripts\python.exe train_weapon_model.py
"""

import shutil
import sys
from pathlib import Path
from ultralytics import YOLO

DATA_YAML  = "data/weapon-detection/data.yaml"
OUTPUT_DIR = "models/runs"
FINAL_PATH = "models/weapon_detector.pt"
LAST_CKPT  = Path(OUTPUT_DIR) / "weapon_detector_v4" / "weights" / "last.pt"


def main():
    resume = "--resume" in sys.argv

    if resume:
        if not LAST_CKPT.exists():
            print(f"ERROR: No checkpoint found at {LAST_CKPT}")
            sys.exit(1)
        print(f"Resuming from {LAST_CKPT}")
        model = YOLO(str(LAST_CKPT))
        model.train(resume=True)
    else:
        print("Training weapon detector (knife + pistol)...")
        print(f"Data: {DATA_YAML}")
        model = YOLO("yolov8s.pt")
        model.train(
            data=DATA_YAML,
            epochs=80,
            patience=15,
            imgsz=640,
            batch=8,
            lr0=0.005,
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
