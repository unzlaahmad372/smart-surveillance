"""Train one detector on the data built by prepare_training_data.py.

    python train_detectors.py weapon --epochs 60
    python train_detectors.py fire --epochs 40

Best weights: <project>/<dataset>/weights/best.pt. Run the same command again to
continue after an interruption. A model goes into config/settings.yaml only after
evaluate_models.py shows it is better than the one in use.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # ultralytics 8.1 on a newer torch (Colab)

import sys

# Preinstalled in Colab and not needed; they break ultralytics 8.1
sys.modules["wandb"] = None
sys.modules["albumentations"] = None

import numpy as np

if not hasattr(np, "trapz"):  # ultralytics 8.1 on a newer numpy (Colab)
    np.trapz = np.trapezoid

import torch
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=("weapon", "fire"))
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--project", default="data/training/runs")
    p.add_argument("--fraction", type=float, default=1.0, help="part of the training data, for a quick test")
    a = p.parse_args()

    device = 0 if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    data = Path(os.environ.get("OMNIGUARD_DATA", "data/training")).resolve() / a.dataset / "data.yaml"
    run = Path(a.project).resolve() / a.dataset
    last, done = run / "weights/last.pt", run / "FINISHED"
    if not done.exists():
        if last.exists():
            YOLO(str(last)).train(resume=True)
        else:
            YOLO(a.model).train(
                data=str(data), epochs=a.epochs, patience=12, imgsz=640, batch=a.batch, device=device,
                project=str(run.parent), name=a.dataset, exist_ok=True, seed=0, fraction=a.fraction,
                cos_lr=True, close_mosaic=10, degrees=5, workers=min(8, os.cpu_count() or 2),
            )
        done.touch()
    best = YOLO(str(run / "weights/best.pt"))
    r = best.val(data=str(data), split="test", device=device, project=str(run.parent),
                 name=f"{a.dataset}_test", exist_ok=True)
    print(f"TEST {a.dataset}: mAP50 {r.box.map50:.3f}, mAP50-95 {r.box.map:.3f}, "
          f"precision {r.box.mp:.3f}, recall {r.box.mr:.3f}")


if __name__ == "__main__":
    main()
