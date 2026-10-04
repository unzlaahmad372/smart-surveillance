"""Detection module for OmniGuard - fully local detector.

All three threat classes run offline on local YOLOv8 models:
  Person  — models/omniguard_yolov8.pt  (falls back to yolov8n.pt)
  Fire    — models/fire_detector.pt     (mandatory)
  Weapon  — models/weapon_detector.pt   (mandatory)
"""

import cv2
import logging
from pathlib import Path
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class Detector:
    def __init__(self, model_path="models/omniguard_yolov8.pt",
                 fire_model_path="models/fire_detector.pt",
                 weapon_model_path="models/weapon_detector.pt",
                 confidence=0.5):
        self.model_path = model_path
        self.fire_model_path = fire_model_path
        self.weapon_model_path = weapon_model_path
        self.confidence = confidence
        self.model = None         # local YOLO for person
        self.fire_model = None    # local YOLO for fire
        self.weapon_model = None  # local YOLO for weapon

    # ── Model loading ────────────────────────────────────────────────────────

    def load_model(self):
        """Load all three local YOLOv8 models."""
        if Path(self.model_path).exists():
            self.model = YOLO(self.model_path)
            logger.info("Person model loaded from %s", self.model_path)
        else:
            logger.warning("Person model not found at %s — using yolov8n.pt", self.model_path)
            self.model = YOLO("yolov8n.pt")

        if not Path(self.fire_model_path).exists():
            raise FileNotFoundError(f"Fire model not found at {self.fire_model_path}")
        self.fire_model = YOLO(self.fire_model_path)
        logger.info("Fire model loaded from %s", self.fire_model_path)

        if not Path(self.weapon_model_path).exists():
            raise FileNotFoundError(f"Weapon model not found at {self.weapon_model_path}")
        self.weapon_model = YOLO(self.weapon_model_path)
        logger.info("Weapon model loaded from %s", self.weapon_model_path)

    # ── Detection ────────────────────────────────────────────────────────────

    def detect(self, frame):
        """
        Run detection on a frame.
        Returns list of: {"class": str, "confidence": float, "bbox": [x1,y1,x2,y2]}
        """
        if self.model is None:
            self.load_model()

        detections = []
        detections.extend(self._detect_person(frame))
        detections.extend(self._detect_fire(frame))
        detections.extend(self._detect_weapon(frame))
        return detections

    def _detect_person(self, frame):
        """Local YOLOv8 person detection."""
        results = self.model(frame, conf=self.confidence, imgsz=320, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_name = results.names[int(box.cls[0])].lower()
            conf = float(box.conf[0])
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            if cls_name == "person":
                detections.append({"class": "person", "confidence": round(conf, 3), "bbox": bbox})
        return detections

    def _detect_fire(self, frame):
        """Local YOLOv8 fire detection."""
        results = self.fire_model(frame, conf=self.confidence, imgsz=320, verbose=False)[0]
        detections = []
        for box in results.boxes:
            conf = float(box.conf[0])
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            detections.append({"class": "fire", "confidence": round(conf, 3), "bbox": bbox})
        return detections

    def _detect_weapon(self, frame):
        """Local YOLOv8 weapon detection."""
        results = self.weapon_model(frame, conf=self.confidence, imgsz=320, verbose=False)[0]
        detections = []
        for box in results.boxes:
            conf = float(box.conf[0])
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            detections.append({"class": "weapon", "confidence": round(conf, 3), "bbox": bbox})
        return detections

    # ── Visualisation ────────────────────────────────────────────────────────

    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame."""
        colors = {
            "person": (0, 255, 0),
            "fire":   (0, 80, 255),
            "weapon": (0, 0, 220),
        }
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = colors.get(det["class"], (255, 255, 255))
            label = f"{det['class']} {det['confidence']:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        return frame
