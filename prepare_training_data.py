"""Build the weapon and fire training sets from the downloaded public datasets.

    python prepare_training_data.py weapon
    python prepare_training_data.py fire

Sources in data/training/ (no account or key needed):
  sohas/           Sohas weapon detection, University of Granada, CC BY-SA 4.0
                   https://github.com/ari-dasci/OD-WeaponDetection
  dfire.zip        D-Fire, CC0 copy  https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo
  coco_val.zip     COCO 2017 val pictures: everyday scenes used as "nothing dangerous here" examples
  coco_labels.zip  COCO labels in YOLO format

Pictures bigger than 640 px are saved smaller (training uses 640), others are linked.
"""

import argparse
import os
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import yaml

ROOT = Path(os.environ.get("OMNIGUARD_DATA", "data/training")).resolve()
MAX_SIDE = 640
COCO_KNIFE, COCO_PHONE = 43, 67
FIRE_NEGATIVES = 2000


def unzip(name, target):
    target = ROOT / target
    if not (target / ".done").exists():
        with zipfile.ZipFile(ROOT / name) as z:
            for member in z.namelist():  # never write outside the target folder
                if not (target / member).resolve().is_relative_to(target.resolve()):
                    raise ValueError(f"unsafe path in {name}: {member}")
            z.extractall(target)
        (target / ".done").touch()
    return target


def coco():
    """Everyday pictures without knives, as (test, train) lists of (picture, label lines).
    Every picture whose COCO number divides by 5 is test only, never training."""
    images = unzip("coco_val.zip", "coco") / "val2017"
    labels = next(unzip("coco_labels.zip", "coco_labels").rglob("labels/val2017"))
    test, train = [], []
    for img in sorted(images.glob("*.jpg")):
        lab = labels / f"{img.stem}.txt"
        lines = lab.read_text().splitlines() if lab.exists() else []
        if not any(int(line.split()[0]) == COCO_KNIFE for line in lines):
            (test if int(img.stem) % 5 == 0 else train).append((img, lines))
    random.Random(0).shuffle(train)
    return test, train


def add(out, split, img, lines, prefix):
    for kind in ("images", "labels"):
        (out / kind / split).mkdir(parents=True, exist_ok=True)
    link = out / "images" / split / f"{prefix}_{img.stem}.jpg"
    if not link.exists():
        pic = cv2.imread(str(img))
        if pic is None:
            print("skipped, cannot read:", img.name)
            return
        scale = MAX_SIDE / max(pic.shape[:2])
        if scale < 1:
            pic = cv2.resize(pic, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(link), pic, [cv2.IMWRITE_JPEG_QUALITY, 92])
        elif img.suffix.lower() in (".jpg", ".jpeg"):
            os.link(img, link)
        else:
            cv2.imwrite(str(link), pic, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (out / "labels" / split / f"{link.stem}.txt").write_text("\n".join(lines))


def finish(out, names):
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(names))}, sort_keys=False))
    for split in ("train", "val", "test", "negatives"):
        labels = list((out / "labels" / split).glob("*.txt"))
        boxes = Counter(names[int(l.split()[0])] for f in labels for l in f.read_text().splitlines())
        print(f"{split:10} {len(labels):6} pictures, boxes: {dict(boxes)}")


def group(name):
    """Video frames / copies of one scene share a group, so they never land in both train and val."""
    return re.sub(r"[\d_().-]+$", "", Path(name).stem) + str(int((re.findall(r"\d+", name) or ["0"])[-1]) // 50)


def weapon():
    src, out = ROOT / "sohas/obj_train_data", ROOT / "weapon"
    names = yaml.safe_load((ROOT / "sohas/dataset.yaml").read_text())["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    phone = next(i for i, n in enumerate(names) if n.lower() in ("smartphone", "phone"))
    for split in ("train", "test"):
        for img in sorted((src / "images" / split).iterdir()):
            lab = src / "labels" / split / f"{img.stem}.txt"
            if not lab.exists():
                continue
            lines = [l for l in lab.read_text().splitlines() if l.strip()]
            target = split
            if split == "train" and random.Random(group(img.name)).random() < 0.1:
                target = "val"
            add(out, target, img, lines, "sohas")
    test, train = coco()
    for part, split in ((test, "negatives"), (train, "train")):
        for img, lines in part:
            phones = [f"{phone} " + " ".join(l.split()[1:5]) for l in lines if int(l.split()[0]) == COCO_PHONE]
            add(out, split, img, phones, "coco")
    finish(out, names)


def fire():
    src, out = unzip("dfire.zip", "dfire"), ROOT / "fire"
    for img in sorted(src.rglob("*.jpg")):
        split = next((s for s in ("train", "val", "test") if s in img.parts), None)
        lab = img.parent.parent / "labels" / f"{img.stem}.txt"
        if split and lab.exists():
            add(out, split, img, lab.read_text().splitlines(), "dfire")
    test, train = coco()
    for part, split in ((test, "negatives"), (train[:FIRE_NEGATIVES], "train")):
        for img, _ in part:
            add(out, split, img, [], "coco")
    finish(out, ["smoke", "fire"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=("weapon", "fire"))
    {"weapon": weapon, "fire": fire}[p.parse_args().dataset]()
