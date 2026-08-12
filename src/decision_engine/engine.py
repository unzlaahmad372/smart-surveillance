"""Intelligent Decision Engine for OmniGuard - Threat assessment and alert control."""

import time
import logging

logger = logging.getLogger(__name__)


class DecisionEngine:
    def __init__(self, confidence_threshold=0.5, cooldown_seconds=30,
                 roi_coords=None, visitor_mode=False, visitor_cooldown=120):
        self.confidence_threshold = confidence_threshold
        self.cooldown_seconds = cooldown_seconds
        self.roi_coords = roi_coords  # [x1, y1, x2, y2] or None
        self.visitor_mode = visitor_mode
        self.visitor_cooldown = visitor_cooldown
        self.last_alert_time = {}  # {detection_class: timestamp}

    def is_in_roi(self, bbox):
        """Check if detection bounding box is within the Region of Interest."""
        if self.roi_coords is None:
            return True

        rx1, ry1, rx2, ry2 = self.roi_coords
        bx1, by1, bx2, by2 = bbox

        # Check if center of detection is inside ROI
        cx = (bx1 + bx2) // 2
        cy = (by1 + by2) // 2

        return rx1 <= cx <= rx2 and ry1 <= cy <= ry2

    def passes_confidence(self, confidence):
        """Check if detection confidence meets threshold."""
        return confidence >= self.confidence_threshold

    def is_duplicate(self, detection_class):
        """Check if alert was recently sent for this class (cooldown)."""
        cooldown = self.visitor_cooldown if self.visitor_mode else self.cooldown_seconds
        last_time = self.last_alert_time.get(detection_class)

        if last_time is None:
            return False

        return (time.time() - last_time) < cooldown

    def evaluate(self, detection, face_result=None):
        """
        Evaluate a detection and decide whether to trigger an alert.

        Args:
            detection: {"class": str, "confidence": float, "bbox": [x1,y1,x2,y2]}
            face_result: {"name": str, "authorized": bool} or None

        Returns:
            {
                "should_alert": bool,
                "reason": str,
                "threat_level": str,  # "none", "low", "high", "critical"
                "details": dict
            }
        """
        det_class = detection["class"]
        confidence = detection["confidence"]
        bbox = detection["bbox"]

        # 1. Confidence check
        if not self.passes_confidence(confidence):
            return self._result(False, "Low confidence", "none", detection)

        # 2. ROI validation
        if not self.is_in_roi(bbox):
            return self._result(False, "Outside ROI", "none", detection)

        # 3. Class-specific evaluation
        if det_class == "person":
            return self._evaluate_person(detection, face_result)
        elif det_class == "fire":
            return self._evaluate_threat(detection, "critical", "Fire detected")
        elif det_class == "weapon":
            return self._evaluate_threat(detection, "critical", "Weapon detected")

        return self._result(False, "Unknown class", "none", detection)

    def _evaluate_person(self, detection, face_result):
        """Evaluate person detection with face recognition result."""
        if face_result and face_result["authorized"]:
            return self._result(
                False,
                f"Authorized user: {face_result['name']}",
                "none",
                detection,
                face_result=face_result,
            )

        # Unknown person
        if self.is_duplicate("person"):
            return self._result(False, "Duplicate alert suppressed", "low", detection)

        self.last_alert_time["person"] = time.time()
        name = face_result["name"] if face_result else "Unidentified"
        return self._result(
            True,
            f"Unknown person detected: {name}",
            "high",
            detection,
            face_result=face_result,
        )

    def _evaluate_threat(self, detection, threat_level, message):
        """Evaluate fire/weapon detection."""
        det_class = detection["class"]

        if self.is_duplicate(det_class):
            return self._result(False, "Duplicate alert suppressed", threat_level, detection)

        self.last_alert_time[det_class] = time.time()
        return self._result(True, message, threat_level, detection)

    def _result(self, should_alert, reason, threat_level, detection, face_result=None):
        return {
            "should_alert": should_alert,
            "reason": reason,
            "threat_level": threat_level,
            "details": {
                "detection": detection,
                "face_result": face_result,
            },
        }

    # --- Configuration Methods ---

    def set_visitor_mode(self, enabled: bool):
        self.visitor_mode = enabled
        logger.info("Visitor Mode %s", "ON" if enabled else "OFF")

    def set_roi(self, coords):
        """Set ROI coordinates [x1, y1, x2, y2] or None to disable."""
        self.roi_coords = coords
        logger.info("ROI updated: %s", coords)

    def set_confidence(self, threshold: float):
        self.confidence_threshold = threshold
        logger.info("Confidence threshold set to %.2f", threshold)
