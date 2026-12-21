"""Detection module for OmniGuard - fully local detector."""

import cv2
import logging
from pathlib import Path
from ultralytics import YOLO

logger = logging.getLogger(__name__)

_FIRE_CLASSES  = {"fire", "smoke"}
_WEAPON_PERSON = {"person"}


class Detector:
    def __init__(self, model_path="models/omniguard_yolov8.pt",
                 fire_model_path="models/fire_detector.pt",
                 weapon_model_path="models/weapon_detector.pt",
                 confidence=0.5):
        self.model_path = model_path
        self.fire_model_path = fire_model_path
        self.weapon_model_path = weapon_model_path
        self.confidence = confidence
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
        if not fire_classes & _FIRE_CLASSES:
            logger.warning(
                "Fire model '%s' has no 'fire' or 'smoke' class — classes found: %s. "
                "Fire detections will be silently empty.",
                self.fire_model_path, fire_classes,
            )
        weapon_classes = {v.lower() for v in self.weapon_model.names.values()} - _WEAPON_PERSON
        if not weapon_classes:
            logger.warning(
                "Weapon model '%s' has no non-person classes — classes found: %s. "
                "Weapon detections will be silently empty.",
                self.weapon_model_path, {v.lower() for v in self.weapon_model.names.values()},
            )

    def _weapon_model_has_person(self):
        return any(v.lower() == "person" for v in self.weapon_model.names.values())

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

        person_bboxes = [p["bbox"] for p in persons]
        weapons = [
            w for w in weapons
            if not any(self._iou(w["bbox"], pb) > 0.6 for pb in person_bboxes)
        ]
        return persons, weapons

    def _detect_person(self, frame):
        """Person-only detection using yolov8n fallback model."""
        results = self.model(frame, conf=self.confidence, imgsz=320, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_name = results.names[int(box.cls[0])].lower()
            if cls_name == "person":
                conf = float(box.conf[0])
                bbox = [int(b) for b in box.xyxy[0].tolist()]
                detections.append({"class": "person", "confidence": round(conf, 3), "bbox": bbox})
        return detections

    def _detect_weapon(self, frame):
        """Weapon-only detection — preserves original class label (knife/pistol/etc)."""
        results = self.weapon_model(frame, conf=self.confidence, imgsz=640, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_name = results.names[int(box.cls[0])].lower()
            if cls_name == "person":
                continue
            conf = float(box.conf[0])
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            detections.append({"class": "weapon", "label": cls_name, "confidence": round(conf, 3), "bbox": bbox})
        return detections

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
        results = self.fire_model(frame, conf=self.confidence, imgsz=640, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_name = results.names[int(box.cls[0])].lower()
            if cls_name not in ("fire", "smoke"):
                continue
            conf = float(box.conf[0])
            bbox = [int(b) for b in box.xyxy[0].tolist()]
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
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = colors.get(det["class"], (255, 255, 255))
            label = f"{det.get('label', det['class'])} {det['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        return frame
