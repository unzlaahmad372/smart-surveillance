"""Intelligent Decision Engine for OmniGuard - Threat assessment and alert control."""

import time
import logging

logger = logging.getLogger(__name__)


# ROI coordinates are always stored for a picture of this size and scaled to the
# real frame, so the same ROI works for the webcam and both Hikvision streams.
ROI_REF_SIZE = (1280, 720)


class DecisionEngine:
    def __init__(self, confidence_threshold=0.5, cooldown_seconds=30,
                 roi_coords=None, visitor_mode=False, visitor_cooldown=120):
        self.confidence_threshold = confidence_threshold
        self.cooldown_seconds = cooldown_seconds  # kept for visitor_mode cooldown reference
        self.roi_coords = roi_coords  # [x1, y1, x2, y2] or None
        self.visitor_mode = visitor_mode
        self.visitor_cooldown = visitor_cooldown

    def is_in_roi(self, bbox, frame_size=ROI_REF_SIZE):
        """Check if the detection box lies in the Region of Interest.

        The ROI is stored for ROI_REF_SIZE, so the box is first scaled from the
        real frame size (width, height). Uses intersection-over-detection-area:
        triggers if at least 50% of the detection box lies inside the ROI.
        """
        if self.roi_coords is None:
            return True

        rx1, ry1, rx2, ry2 = self.roi_coords
        sx = ROI_REF_SIZE[0] / frame_size[0]
        sy = ROI_REF_SIZE[1] / frame_size[1]
        bx1, by1, bx2, by2 = bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy

        # Intersection rectangle
        ix1, iy1 = max(rx1, bx1), max(ry1, by1)
        ix2, iy2 = min(rx2, bx2), min(ry2, by2)
        inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        det_area = max(1, (bx2 - bx1) * (by2 - by1))
        return (inter_area / det_area) >= 0.5

    def passes_confidence(self, confidence):
        """Check if detection confidence meets threshold."""
        return confidence >= self.confidence_threshold

    def evaluate(self, detection, face_result=None, frame_size=ROI_REF_SIZE):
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
        if not self.is_in_roi(bbox, frame_size):
            return self._result(False, "Outside ROI", "none", detection)

        # 3. Class-specific evaluation
        if det_class == "person":
            return self._evaluate_person(detection, face_result)
        elif det_class == "fire":
            return self._evaluate_threat(detection, "critical",
                                         "Smoke detected" if detection.get("label") == "smoke" else "Fire detected")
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

        # Unknown person — visitor mode downgrades severity and suppresses alerts
        name = face_result["name"] if face_result else "Unidentified"
        if self.visitor_mode:
            return self._result(
                False,
                f"Visitor mode: unknown person logged only ({name})",
                "low",
                detection,
                face_result=face_result,
            )

        return self._result(
            True,
            f"Unknown person detected: {name}",
            "high",
            detection,
            face_result=face_result,
        )

    def _evaluate_threat(self, detection, threat_level, message):
        """Evaluate fire/weapon detection."""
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
