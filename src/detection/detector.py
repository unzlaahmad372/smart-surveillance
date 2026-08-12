"""Detection module for OmniGuard - YOLOv8 object detection."""

import cv2
import logging
import numpy as np
from pathlib import Path
from ultralytics import YOLO

logger = logging.getLogger(__name__)

TARGET_CLASSES = ["person", "fire", "weapon"]


class Detector:
    def __init__(self, model_path="models/omniguard_yolov8.pt", confidence=0.5):
        self.model_path = model_path
        self.confidence = confidence
        self.model = None

    def load_model(self):
        """Load the YOLOv8 model."""
        if not Path(self.model_path).exists():
            logger.warning("Custom model not found at %s, using pretrained yolov8n.pt", self.model_path)
            self.model = YOLO("yolov8n.pt")
        else:
            self.model = YOLO(self.model_path)
        logger.info("YOLOv8 model loaded successfully.")

    def detect(self, frame):
        """
        Run detection on a frame.
        Returns list of detections: [{"class": str, "confidence": float, "bbox": [x1,y1,x2,y2]}]
        """
        if self.model is None:
            self.load_model()

        results = self.model(frame, conf=self.confidence, verbose=False)[0]
        detections = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = results.names[cls_id].lower()
            conf = float(box.conf[0])
            bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

            # Filter only target classes
            if cls_name in TARGET_CLASSES:
                detections.append({
                    "class": cls_name,
                    "confidence": round(conf, 3),
                    "bbox": [int(b) for b in bbox],
                })

        return detections

    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame."""
        colors = {
            "person": (0, 255, 0),
            "fire": (0, 0, 255),
            "weapon": (0, 0, 200),
        }

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = colors.get(det["class"], (255, 255, 255))
            label = f"{det['class']} {det['confidence']:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return frame
