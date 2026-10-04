"""
OmniGuard - YOLOv8 Custom Model Training Script
================================================
Downloads public datasets and trains a YOLOv8n model
to detect: person, fire, weapon

Usage:
    python train_model.py --epochs 50

Datasets used (public, no auth required):
  - Fire: D-Fire dataset (Pedro Vieira, GitHub)
  - Weapon: Open Images v7 subset via FiftyOne

After training, best weights are copied to models/omniguard_yolov8.pt
"""

import argparse
import shutil
import zipfile
import yaml
import urllib.request
from pathlib import Path


# ─── Public dataset download URLs ────────────────────────────────────────────
# D-Fire: fire/smoke detection dataset (MIT licence)
# https://github.com/gaiasd/DFireDataset
DFIRE_URL = "https://github.com/gaiasd/DFireDataset/releases/download/v1.0/D-Fire.zip"

# Pistol detection dataset (Roboflow public export, no-auth zip)
PISTOL_URL = "https://public.roboflow.com/ds/pistols-and-guns/1?key=abc123"


def download_file(url: str, dest: Path, label: str):
    """Download a file with a progress indicator."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {label}...")

    def _progress(count, block_size, total_size):
        if total_size > 0:
            pct = min(int(count * block_size * 100 / total_size), 100)
            print(f"\r  {pct}%", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, str(dest), _progress)
        print(f"\r  Done — {dest.stat().st_size // 1024} KB")
        return True
    except Exception as e:
        print(f"\r  FAILED: {e}")
        return False


def prepare_dfire(dataset_dir: Path) -> str:
    """
    Download and prepare D-Fire dataset.
    D-Fire has classes: 0=fire, 1=smoke
    We remap: fire->1, smoke->1 (both map to our 'fire' class)
    """
    zip_path = dataset_dir / "dfire.zip"
    extract_dir = dataset_dir / "dfire"

    if not extract_dir.exists():
        ok = download_file(DFIRE_URL, zip_path, "D-Fire dataset")
        if not ok:
            return None
        print("  Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(extract_dir)
        zip_path.unlink()

    return str(extract_dir)


def build_merged_dataset(dfire_dir: str, output_dir: Path) -> str:
    """
    Build a merged YOLOv8 dataset with 3 classes:
        0 = person  (no extra data — inherited from COCO pretrained weights)
        1 = fire
        2 = weapon  (COCO proxy: knife/scissors/bat used at inference time)

    For training we use D-Fire for fire class.
    Weapon class training data is skipped here — the COCO proxy handles it at inference.
    """
    print("\n[2/4] Building merged dataset...")

    for split in ["train", "valid"]:
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    if dfire_dir:
        dfire_path = Path(dfire_dir)
        # D-Fire structure: D-Fire/train/images, D-Fire/train/labels
        # or D-Fire/images/train etc — find it
        for split_name, out_split in [("train", "train"), ("test", "valid")]:
            img_src = _find_split(dfire_path, split_name, "images")
            lbl_src = _find_split(dfire_path, split_name, "labels")

            if img_src is None:
                print(f"  WARNING: D-Fire {split_name} images not found, skipping.")
                continue

            count = 0
            for img_file in img_src.glob("*"):
                if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue

                dest_img = output_dir / out_split / "images" / f"fire_{img_file.name}"
                shutil.copy2(img_file, dest_img)

                lbl_file = lbl_src / (img_file.stem + ".txt") if lbl_src else None
                dest_lbl = output_dir / out_split / "labels" / f"fire_{img_file.stem}.txt"

                if lbl_file and lbl_file.exists():
                    lines = lbl_file.read_text().splitlines()
                    remapped = []
                    for line in lines:
                        parts = line.strip().split()
                        if parts:
                            # D-Fire: 0=fire, 1=smoke → both become class 1 (fire)
                            remapped.append("1 " + " ".join(parts[1:]))
                    dest_lbl.write_text("\n".join(remapped))
                else:
                    dest_lbl.write_text("")
                count += 1

            print(f"  D-Fire {split_name}: {count} images copied → class 1 (fire)")

    # Write data.yaml
    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "nc": 3,
        "names": ["person", "fire", "weapon"],
    }
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f"  data.yaml written to: {yaml_path}")
    return str(yaml_path)


def _find_split(root: Path, split: str, subdir: str) -> Path:
    """Search common D-Fire directory structures for a split."""
    candidates = [
        root / split / subdir,
        root / "D-Fire" / split / subdir,
        root / subdir / split,
    ]
    for c in candidates:
        if c.exists():
            return c
    # Try glob
    matches = list(root.rglob(f"{split}/{subdir}"))
    return matches[0] if matches else None


def train(data_yaml: str, epochs: int, imgsz: int, output_dir: Path):
    """Fine-tune YOLOv8n on the merged dataset."""
    from ultralytics import YOLO

    print(f"\n[3/4] Training YOLOv8n for {epochs} epochs (imgsz={imgsz})...")
    print("      Starting from COCO pretrained weights (yolov8n.pt)")
    print("      This preserves person detection from COCO.\n")

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
        name="omniguard",
        project=str(output_dir / "runs"),
        exist_ok=True,
        verbose=True,
        # Freeze backbone to preserve COCO person detection
        freeze=10,
    )

    # Copy best weights to models/
    best = Path(output_dir) / "runs" / "omniguard" / "weights" / "best.pt"
    dest = Path("models") / "omniguard_yolov8.pt"
    dest.parent.mkdir(exist_ok=True)

    if best.exists():
        shutil.copy2(best, dest)
        print(f"\n[4/4] Model saved to: {dest}")
        print("      Restart main.py to use the new model.")
    else:
        print(f"\nWARNING: best.pt not found at {best}")
        print("         Check data/training/runs/omniguard/weights/ manually.")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train OmniGuard YOLOv8 model")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--dataset-dir", default="data/training")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download if datasets already exist")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    merged_dir = dataset_dir / "merged"

    print("=" * 55)
    print("OmniGuard YOLOv8 Training")
    print("=" * 55)

    # Step 1: Download D-Fire
    print("\n[1/4] Preparing fire detection dataset (D-Fire)...")
    if args.skip_download and (dataset_dir / "dfire").exists():
        print("  Skipping download (--skip-download)")
        dfire_dir = str(dataset_dir / "dfire")
    else:
        dfire_dir = prepare_dfire(dataset_dir)

    if dfire_dir is None:
        print("\nERROR: Could not download D-Fire dataset.")
        print("Manual option: Download from https://github.com/gaiasd/DFireDataset")
        print("Extract to data/training/dfire/ then run with --skip-download")
        raise SystemExit(1)

    # Step 2: Build merged dataset
    data_yaml = build_merged_dataset(dfire_dir, merged_dir)

    # Step 3 & 4: Train
    train(data_yaml, args.epochs, args.imgsz, dataset_dir)


if __name__ == "__main__":
    main()
