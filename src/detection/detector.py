"""Detection module for OmniGuard - fully local detector."""

import cv2
import logging
from pathlib import Path
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Only these classes raise a weapon alert. The retrained model also knows phone,
# wallet, banknote and card, so it can tell them apart from a weapon.
WEAPON_CLASSES = {"weapon", "pistol", "knife", "gun", "handgun", "rifle"}
# The fire model takes hazy room light for smoke and then marks the whole picture (0.75-0.83 live).
# Such a box needs more confidence. Checked on 700 D-Fire pictures: 0 of 71 smoke finds are lost.
HAZE_SHARE, HAZE_CONFIDENCE = 0.6, 0.87
# The weapon model looks at each picture twice: 640 finds weapons close to the camera,
# 1280 finds small ones far away. Tested 21 Dec 2026 (conf 0.75): close 87.7% -> 89.7%,
# far (1/5 of the picture) 9.3% -> 49.3%; false alarms stay 0% on home and everyday pictures.
WEAPON_SIZES = (640, 1280)


def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.0


class Detector:
    def __init__(self, model_path="models/omniguard_yolov8.pt",
                 fire_model_path="models/fire_detector.pt",
                 weapon_model_path="models/weapon_detector.pt",
                 confidence=0.5,
                 fire_confidence=0.75,
                 weapon_confidence=0.75):
        self.model_path = model_path
        self.fire_model_path = fire_model_path
        self.weapon_model_path = weapon_model_path
        self.confidence = confidence              # person threshold
        self.fire_confidence = fire_confidence    # fire/smoke threshold (strict)
        self.weapon_confidence = weapon_confidence  # weapon threshold (strict)
        self.model = None
        self.fire_model = None
        self.weapon_model = None

    def load_model(self):
        if Path(self.model_path).exists():
            self.model = YOLO(self.model_path)
            logger.info("Person model loaded from %s", self.model_path)
        else:
            logger.warning("Person model not found at %s — using yolov8n.pt", self.model_path)
            self.model = YOLO("yolov8n.pt")

        if not Path(self.fire_model_path).exists():
            raise FileNotFoundError(f"Fire model not found at {self.fire_model_path}")
        self.fire_model = YOLO(self.fire_model_path)
        logger.info("Fire model loaded from %s — classes: %s", self.fire_model_path, self.fire_model.names)

        if not Path(self.weapon_model_path).exists():
            raise FileNotFoundError(f"Weapon model not found at {self.weapon_model_path}")
        self.weapon_model = YOLO(self.weapon_model_path)
        logger.info("Weapon model loaded from %s — classes: %s", self.weapon_model_path, self.weapon_model.names)

        self._validate_models()

    def _validate_models(self):
        """Warn if loaded models don't contain the expected class names."""
        fire_classes = {v.lower() for v in self.fire_model.names.values()}
        if not fire_classes & {"fire", "smoke"}:
            logger.warning("Fire model '%s' has no 'fire' or 'smoke' class — classes found: %s. "
                           "Fire detections will be silently empty.", self.fire_model_path, fire_classes)
        weapon_classes = {v.lower() for v in self.weapon_model.names.values()}
        if not weapon_classes & WEAPON_CLASSES:
            logger.warning("Weapon model '%s' has no weapon class %s — classes found: %s. "
                           "Weapon detections will be silently empty.",
                           self.weapon_model_path, sorted(WEAPON_CLASSES), weapon_classes)

    def _weapon_model_has_person(self):
        # CHANGED: person detection ALWAYS uses the dedicated person model
        # (yolov8n.pt), because the small weapon model is weak at persons.
        # The weapon model is used for the "weapon" class only.
        return False

    @staticmethod
    def _iou(a, b):
        """Intersection-over-Union of two [x1,y1,x2,y2] boxes."""
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return inter / (area_a + area_b - inter)

    def _detect_person_and_weapon(self, frame):
        """Run weapon model once, split results into person and weapon detections.
        Weapon boxes that overlap a person box by >0.6 IoU are false positives
        (model labelling the person body as weapon) and are discarded.
        """
        results = self.weapon_model(frame, conf=self.confidence, imgsz=640, verbose=False)[0]
        persons, weapons = [], []
        for box in results.boxes:
            cls_name = results.names[int(box.cls[0])].lower()
            conf = float(box.conf[0])
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            if cls_name == "person":
                persons.append({"class": "person", "confidence": round(conf, 3), "bbox": bbox})
            else:
                weapons.append({"class": "weapon", "label": cls_name, "confidence": round(conf, 3), "bbox": bbox})

        # Filter out weapon boxes that are essentially the same as a person box
        person_bboxes = [p["bbox"] for p in persons]
        weapons = [
            w for w in weapons
            if not any(self._iou(w["bbox"], pb) > 0.6 for pb in person_bboxes)
        ]
        return persons, weapons

    # COCO classes jo hathiyar nahi hain lekin weapon model inhe aksar hathiyar samajh leta hai
    BENIGN_COCO = {"cell phone", "remote", "mouse", "toothbrush"}

    def _detect_person(self, frame):
        """Person detection (yolov8n). Saath mein phone/remote jaise 'benign' objects ke boxes
        bhi yaad rakhta hai, taake weapon model ke false alarms hataye ja sakein."""
        results = self.model(frame, conf=0.25, imgsz=416, verbose=False)[0]
        detections, benign = [], []
        for box in results.boxes:
            cls_name = results.names[int(box.cls[0])].lower()
            conf = float(box.conf[0])
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            if cls_name == "person" and conf >= self.confidence:
                detections.append({"class": "person", "confidence": round(conf, 3), "bbox": bbox})
            elif cls_name in self.BENIGN_COCO:
                benign.append(bbox)
        self._benign_boxes = benign
        return detections

    def suppress_benign_weapons(self, detections):
        """Jo weapon box kisi phone/remote ke upar baitha ho (>=40% overlap), use hata do."""
        benign = getattr(self, "_benign_boxes", [])
        if not benign:
            return detections
        out = []
        for d in detections:
            if d["class"] == "weapon":
                wb = d["bbox"]
                wa = max(1, (wb[2] - wb[0]) * (wb[3] - wb[1]))
                skip = False
                for bb in benign:
                    ix1, iy1 = max(wb[0], bb[0]), max(wb[1], bb[1])
                    ix2, iy2 = min(wb[2], bb[2]), min(wb[3], bb[3])
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    if inter / wa >= 0.4:
                        skip = True
                        break
                if skip:
                    continue
            out.append(d)
        return out

    def _detect_weapon(self, frame):
        """Weapon-only detection when weapon model has no person class."""
        detections = []
        # A small picture (Hikvision sub stream 640x360) gains nothing from the bigger size
        for size in [s for i, s in enumerate(WEAPON_SIZES) if i == 0 or s <= max(frame.shape[:2])]:
            results = self.weapon_model(frame, conf=self.weapon_confidence, imgsz=size, verbose=False)[0]
            for box in results.boxes:
                cls_name = results.names[int(box.cls[0])].lower()
                if cls_name not in WEAPON_CLASSES:
                    continue
                conf = float(box.conf[0])
                if conf < self.weapon_confidence:
                    continue
                bbox = [int(b) for b in box.xyxy[0].tolist()]
                detections.append({"class": "weapon", "confidence": round(conf, 3), "bbox": bbox, "label": cls_name})
        # The same weapon seen at both sizes: keep the surer box
        kept = []
        for d in sorted(detections, key=lambda d: -d["confidence"]):
            if all(_overlap(d["bbox"], k["bbox"]) < 0.5 for k in kept):
                kept.append(d)
        return kept

    def reload_person_model(self, path: str):
        self.model = YOLO(path)
        self.model_path = path
        logger.info("Person model reloaded: %s — classes: %s", path, self.model.names)

    def reload_fire_model(self, path: str):
        self.fire_model = YOLO(path)
        self.fire_model_path = path
        logger.info("Fire model reloaded: %s — classes: %s", path, self.fire_model.names)
        self._validate_models()

    def _detect_fire(self, frame):
        """Fire/smoke detection — accepts any class from the fire model."""
        results = self.fire_model(frame, conf=self.fire_confidence, imgsz=640, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_name = results.names[int(box.cls[0])].lower()
            if cls_name not in ("fire", "smoke"):
                continue
            conf = float(box.conf[0])
            if conf < self.fire_confidence:
                continue
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            share = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / (frame.shape[0] * frame.shape[1])
            if cls_name == "smoke" and share >= HAZE_SHARE and conf < HAZE_CONFIDENCE:
                continue  # hazy light in the room, not smoke
            detections.append({"class": "fire", "confidence": round(conf, 3), "bbox": bbox, "label": cls_name})
        return detections

    def reload_weapon_model(self, path: str):
        self.weapon_model = YOLO(path)
        self.weapon_model_path = path
        logger.info("Weapon model reloaded: %s — classes: %s", path, self.weapon_model.names)
        self._validate_models()

    def detect(self, frame):
        if self.model is None:
            self.load_model()
        if self._weapon_model_has_person():
            persons, weapons = self._detect_person_and_weapon(frame)
        else:
            persons, weapons = self._detect_person(frame), self._detect_weapon(frame)
        return persons + self._detect_fire(frame) + weapons

    def draw_detections(self, frame, detections):
        colors = {
            "person": (0, 255, 0),
            "fire":   (0, 80, 255),
            "weapon": (0, 0, 220),
        }
        # The live page shows the picture 640 px wide: keep text and lines readable there
        size = max(1.0, frame.shape[1] / 640)
        thick = max(2, round(2 * size))
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = colors.get(det["class"], (255, 255, 255))
            label = f"{det.get('label', det['class'])} {det['confidence']:.2f}"
            if det["class"] == "person":
                name = det.get("name")
                label = name.title() if name else "Checking..."
                if name == "Unknown":
                    color = (0, 140, 255)  # orange
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * size, thick)
            top = max(y1, th + 14)  # keep the label inside the picture
            cv2.rectangle(frame, (x1, top - th - 14), (x1 + tw + 8, top), color, -1)
            cv2.putText(frame, label, (x1 + 4, top - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8 * size, (0, 0, 0), thick)
        return frame
