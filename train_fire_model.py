"""
OmniGuard - Fire Detection Model Training Script
=================================================
Downloads fire dataset from Roboflow workspace and trains YOLOv8n locally.
Produces: models/fire_detector.pt

Usage:
    python train_fire_model.py --epochs 30
    python train_fire_model.py --epochs 30 --skip-download
"""

import os, sys, shutil, yaml
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

DATASET_DIR = Path("data/training/fire_dataset")
MODEL_OUT   = Path("models/fire_detector.pt")
API_KEY     = os.getenv("ROBOFLOW_API_KEY", "")

# Classes to keep → remap to class 0 (fire)
KEEP_AS_FIRE = {"fire", "smoke"}


def download_dataset():
    print("[1/4] Downloading fire dataset via Roboflow SDK...")
    from roboflow import Roboflow

    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace("yawar-hadi").project("fire-detection-rsqrr-qq6nl")
    version = project.version(1)
    dataset = version.download("yolov8", location=str(DATASET_DIR), overwrite=True)
    print(f"  Dataset downloaded to: {dataset.location}")
    return dataset.location


def remap_labels(dataset_location: str):
    """Remap all labels to single class 0 = fire. Discard light/no-fire."""
    print("[2/4] Remapping labels...")

    base = Path(dataset_location)
    yaml_path = base / "data.yaml"

    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    orig_names = data.get("names", [])
    print(f"  Original classes: {orig_names}")

    remap = {}
    for i, name in enumerate(orig_names):
        remap[i] = 0 if name.lower() in KEEP_AS_FIRE else None

    kept = discarded = 0
    for lbl_file in base.rglob("*.txt"):
        if lbl_file.parent.name != "labels":
            continue
        lines = lbl_file.read_text().splitlines()
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            new_cls = remap.get(int(parts[0]))
            if new_cls is not None:
                new_lines.append(f"{new_cls} " + " ".join(parts[1:]))
                kept += 1
            else:
                discarded += 1
        lbl_file.write_text("\n".join(new_lines))

    print(f"  Labels kept: {kept}, discarded: {discarded}")

    # Fix paths to absolute and update classes
    data["path"] = str(base.resolve())
    data["train"] = "train/images"
    data["val"]   = "valid/images"
    data["test"]  = "test/images"
    data["names"] = ["fire"]
    data["nc"] = 1
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)
    print("  data.yaml updated: nc=1, names=['fire'], absolute paths set")
    return str(yaml_path)


def train(data_yaml: str, epochs: int):
    print(f"\n[3/4] Training YOLOv8n for {epochs} epochs...")
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=8,
        name="fire_detector",
        project="data/training/runs",
        exist_ok=True,
        verbose=True,
    )

    best = Path("data/training/runs/fire_detector/weights/best.pt")
    MODEL_OUT.parent.mkdir(exist_ok=True)
    if best.exists():
        shutil.copy2(best, MODEL_OUT)
        print(f"\n[4/4] Fire model saved to: {MODEL_OUT}")
    else:
        print(f"\nWARNING: best.pt not found at {best}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    if not API_KEY:
        print("ERROR: ROBOFLOW_API_KEY not set in .env")
        sys.exit(1)

    if not args.skip_download:
        location = download_dataset()
    else:
        print("[1/4] Skipping download.")
        location = str(DATASET_DIR)

    data_yaml = remap_labels(location)
    train(data_yaml, args.epochs)
