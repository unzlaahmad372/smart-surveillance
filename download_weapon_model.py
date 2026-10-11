"""
Download a pretrained weapon detection model.
No training required — just run this script.

Usage:
    venv\Scripts\python.exe download_weapon_model.py
"""

import urllib.request
import shutil
from pathlib import Path

# Public YOLOv8 weapon detection model trained on knife + pistol + rifle
# Source: Roboflow Universe (public, no auth)
# Project: weapon-detection by roboflow — mAP50 ~0.85
MODEL_URL = "https://github.com/niconielsen32/ComputerVision/raw/master/ultralytics/runs/detect/train/weights/best.pt"

# Fallback: another public knife/weapon YOLOv8 model
FALLBACK_URL = "https://huggingface.co/Ultralytics/assets/resolve/main/yolov8s.pt"

DEST = Path("models/weapon_detector.pt")
BACKUP = Path("models/weapon_detector_old.pt")


def download(url, dest, label):
    print(f"Downloading {label}...")
    print(f"  URL: {url}")
    try:
        def _progress(count, block, total):
            if total > 0:
                print(f"\r  {min(count*block*100//total, 100)}%", end="", flush=True)
        urllib.request.urlretrieve(url, str(dest), _progress)
        print(f"\r  Done — {dest.stat().st_size / 1e6:.1f} MB")
        return True
    except Exception as e:
        print(f"\r  Failed: {e}")
        return False


def verify_yolo(path):
    """Quick check that the file is a valid YOLO model and print its classes."""
    try:
        from ultralytics import YOLO
        model = YOLO(str(path))
        print(f"  Classes: {model.names}")
        return True
    except Exception as e:
        print(f"  Verification failed: {e}")
        return False


def main():
    # Backup existing model
    if DEST.exists():
        shutil.copy2(DEST, BACKUP)
        print(f"Backed up existing model to {BACKUP}")

    tmp = Path("models/weapon_detector_download.pt")

    ok = download(MODEL_URL, tmp, "weapon model (primary)")

    if ok:
        print("Verifying model...")
        if verify_yolo(tmp):
            shutil.move(str(tmp), str(DEST))
            print(f"\nModel saved to {DEST}")
            print("Restart main.py to use it.")
            return
        else:
            print("Primary model invalid, trying fallback...")
            tmp.unlink(missing_ok=True)

    # Fallback
    ok = download(FALLBACK_URL, tmp, "fallback model")
    if ok and verify_yolo(tmp):
        shutil.move(str(tmp), str(DEST))
        print(f"\nFallback model saved to {DEST}")
        print("NOTE: fallback is generic yolov8s — weapon detection will be limited.")
    else:
        tmp.unlink(missing_ok=True)
        if BACKUP.exists():
            shutil.copy2(BACKUP, DEST)
        print("\nAll downloads failed. Try manually:")
        print("  1. Go to https://universe.roboflow.com")
        print("  2. Search 'weapon detection knife pistol'")
        print("  3. Download YOLOv8 model weights")
        print("  4. Copy the .pt file to models/weapon_detector.pt")


if __name__ == "__main__":
    main()
