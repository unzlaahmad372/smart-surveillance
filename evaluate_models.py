"""Compare weapon and fire models on pictures that are never used for training.

    python evaluate_models.py --weapon models/weaponDetection.pt models/new.pt
    python evaluate_models.py --fire models/fire_smoke.pt models/new_fire.pt

Weapon groups:
  weapons   Sohas test pictures with a pistol or knife   -> higher is better
  similar   Sohas test pictures with phone, wallet, card -> false alarms, lower is better
  everyday  COCO pictures without knives                 -> false alarms, lower is better
  home      our own evidence/ up to 20 Dec 2026, checked by eye: no weapon, no fire
            (many were saved BECAUSE the old models gave a false alarm, so this
            group is harder for the old models)
A picture counts as "found" only if a box overlaps a real weapon (IoU >= 0.3).
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.decision_engine.identity import iou
from src.detection.detector import WEAPON_CLASSES

SOHAS = Path("data/training/sohas/obj_train_data")
EVERYDAY = Path("data/training/coco_eval")
LAST_HOME_DAY = "20261220"
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.75)
FIRE_CLASSES = {"fire", "smoke"}


def home():
    return [(p, []) for p in sorted(Path("evidence").glob("*_*_*.jpg")) if p.stem.split("_")[1] <= LAST_HOME_DAY]


def everyday():
    return [(p, []) for p in sorted(EVERYDAY.glob("*.jpg"))]


def sohas():
    weapons, similar = [], []
    for p in sorted((SOHAS / "images/test").glob("*")):
        label = SOHAS / "labels/test" / f"{p.stem}.txt"
        if not label.exists():
            continue
        boxes = [l.split() for l in label.read_text().splitlines() if l.strip()]
        real = [[float(v) for v in b[1:5]] for b in boxes if int(b[0]) in (0, 2)]  # pistol, knife
        (weapons if real else similar).append((p, real))
    return weapons, similar


def scores(model, items, classes, device, max_area, imgsz=640):
    """Best alert score of each picture (for real weapons: best score on the right place)."""
    out = []
    for path, real in items:
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        truth = [[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h] for x, y, bw, bh in real]
        r = model(img, conf=0.1, imgsz=imgsz, device=device, verbose=False)[0]
        best = 0.0
        for b in r.boxes:
            box = b.xyxy[0].tolist()
            if r.names[int(b.cls)].lower() not in classes:
                continue
            if (box[2] - box[0]) * (box[3] - box[1]) > max_area * w * h:
                continue
            if truth and max(iou(box, t) for t in truth) < 0.3:
                continue
            best = max(best, float(b.conf))
        out.append(best)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weapon", nargs="*", default=[])
    p.add_argument("--fire", nargs="*", default=[])
    p.add_argument("--max-area", type=float, default=1.0, help="ignore boxes bigger than this part of the picture")
    p.add_argument("--device", default="mps")
    p.add_argument("--imgsz", type=int, default=640, help="picture size given to the model")
    a = p.parse_args()
    if a.weapon:
        weapons, similar = sohas()
        groups = [("weapons", weapons), ("similar", similar), ("everyday", everyday()), ("home", home())]
        jobs = [(m, groups, WEAPON_CLASSES) for m in a.weapon]
    else:
        jobs = []
    jobs += [(m, [("everyday", everyday()), ("home", home())], FIRE_CLASSES) for m in a.fire]
    for path, groups, classes in jobs:
        model = YOLO(path)
        print(f"\n{path} (max box area {a.max_area:.0%})")
        print(f"{'group':10}{'pictures':>9}" + "".join(f"{'>=' + str(t):>8}" for t in THRESHOLDS))
        for name, items in groups:
            s = scores(model, items, classes, a.device, a.max_area, a.imgsz)
            if s:
                print(f"{name:10}{len(s):9}" + "".join(f"{sum(x >= t for x in s) / len(s):8.1%}" for t in THRESHOLDS))


if __name__ == "__main__":
    main()
