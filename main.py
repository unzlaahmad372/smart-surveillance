"""OmniGuard: Intelligent Home Security System - Main Entry Point"""

import os
import cv2
import time
import logging
import threading
from pathlib import Path

import yaml
import uvicorn
from dotenv import load_dotenv

load_dotenv()

Path("logs").mkdir(exist_ok=True)
Path("evidence").mkdir(exist_ok=True)
Path("data/faces").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/omniguard.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

from src.camera.camera import Camera
from src.detection.detector import Detector
from src.face_recognition.recognizer import FaceRecognizer
from src.decision_engine.engine import DecisionEngine
from src.notifications.notifier import NotificationManager
from src.storage.database import init_db, log_detection, log_alert, update_detection, get_detection_stats
from src.dashboard.app import app, setup_default_admin, set_instances


def load_config():
    config_path = Path("config/settings.yaml")
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def save_evidence(frame, detection_class):
    """Save evidence image and return path."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{detection_class}_{timestamp}.jpg"
    path = Path("evidence") / filename
    cv2.imwrite(str(path), frame)
    return str(path)


class EventTracker:
    """Tracks active detection events for deduplication.
    
    Industry standard: one log entry per presence session.
    Same object in same area within the dedup window = same event.
    """

    def __init__(self, dedup_windows=None):
        self.dedup_windows = dedup_windows or {
            "person": 15,
            "fire": 10,
            "weapon": 10,
        }
        # {event_key: {"det_id", "confidence", "last_seen", "evidence_path"}}
        self.active_events = {}

    def _event_key(self, detection_class, person_name=None):
        """Generate a unique key for deduplication."""
        if detection_class == "person" and person_name:
            return f"{detection_class}:{person_name}"
        return detection_class

    def is_duplicate(self, detection_class, person_name=None):
        """Check if this detection is part of an active event."""
        key = self._event_key(detection_class, person_name)
        event = self.active_events.get(key)
        if event is None:
            return False
        window = self.dedup_windows.get(detection_class, 15)
        return (time.time() - event["last_seen"]) < window

    def start_event(self, detection_class, det_id, confidence, person_name=None, evidence_path=None):
        """Register a new detection event."""
        key = self._event_key(detection_class, person_name)
        self.active_events[key] = {
            "det_id": det_id,
            "max_confidence": confidence,
            "last_seen": time.time(),
            "evidence_path": evidence_path,
        }

    def update_event(self, detection_class, confidence, person_name=None, evidence_path=None):
        """Update an active event with new data. Returns det_id if updated."""
        key = self._event_key(detection_class, person_name)
        event = self.active_events.get(key)
        if event is None:
            return None

        event["last_seen"] = time.time()
        new_evidence = None

        # Keep best evidence (highest confidence frame)
        if confidence > event["max_confidence"]:
            event["max_confidence"] = confidence
            new_evidence = evidence_path

        update_detection(event["det_id"], confidence, new_evidence)
        return event["det_id"]

    def cleanup_expired(self):
        """Remove events that have expired their dedup window."""
        now = time.time()
        expired = [
            key for key, ev in self.active_events.items()
            if (now - ev["last_seen"]) > self.dedup_windows.get(key.split(":")[0], 15)
        ]
        for key in expired:
            del self.active_events[key]


def surveillance_loop(camera, detector, face_recognizer, engine, notifier, dedup_windows=None):
    """Main surveillance processing loop with event-based deduplication."""
    logger.info("Surveillance loop started.")
    tracker = EventTracker(dedup_windows)

    while True:
        frame = camera.read_frame()
        if frame is None:
            time.sleep(0.1)
            continue

        h, w = frame.shape[:2]

        # Run YOLOv8 detection
        detections = detector.detect(frame)

        # Cleanup expired events periodically
        tracker.cleanup_expired()

        for det in detections:
            # Face recognition for person detections
            face_result = None
            if det["class"] == "person":
                face_result = face_recognizer.identify(frame, bbox=det["bbox"])

            # Decision engine evaluation (ROI + confidence + auth check only)
            decision = engine.evaluate(det, face_result)

            person_name = face_result["name"] if face_result else None
            is_auth = face_result["authorized"] if face_result else False
            severity = decision["threat_level"]

            # Skip noise (low confidence / out of ROI / duplicate suppressed by engine)
            if severity == "none" and not is_auth:
                continue

            # --- Event Deduplication ---
            if tracker.is_duplicate(det["class"], person_name):
                # Same event still active — just update last_seen & best frame
                tracker.update_event(
                    det["class"], det["confidence"], person_name
                )
                continue

            # --- New Event: log it ---
            evidence_path = None
            action_taken = None

            if is_auth:
                action_taken = "authorized_access"
            elif severity in ("high", "critical"):
                evidence_path = save_evidence(frame, det["class"])
                action_taken = "alert_triggered"
            else:
                action_taken = "logged"

            threat_type = None
            if det["class"] == "person" and not is_auth:
                threat_type = "intrusion"
            elif det["class"] == "fire":
                threat_type = "fire_hazard"
            elif det["class"] == "weapon":
                threat_type = "armed_threat"

            det_id = log_detection(
                detection_class=det["class"],
                confidence=det["confidence"],
                severity=severity if severity != "none" else "info",
                threat_type=threat_type,
                is_authorized=is_auth,
                person_name=person_name,
                in_roi=engine.is_in_roi(det["bbox"]),
                bbox=det["bbox"],
                frame_size=(w, h),
                evidence_path=evidence_path,
                action_taken=action_taken,
            )

            # Register in tracker
            tracker.start_event(det["class"], det_id, det["confidence"], person_name, evidence_path)

            # Send notifications for high/critical threats
            if severity in ("high", "critical") and not is_auth:
                subject = f"{severity.upper()}: {decision['reason']}"
                body = (
                    f"Threat Type: {threat_type}\n"
                    f"Detection: {det['class']}\n"
                    f"Confidence: {det['confidence']:.2f}\n"
                    f"Severity: {severity}\n"
                    f"Location: bbox {det['bbox']}\n"
                    f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"Reason: {decision['reason']}"
                )
                sent_via = notifier.notify(subject, body, evidence_path)

                if sent_via:
                    log_alert(det_id, det["class"], severity, decision["reason"], ",".join(sent_via))

                logger.warning("ALERT [%s] %s: %s", severity.upper(), threat_type, decision["reason"])

        # Draw detections on frame (for live feed)
        detector.draw_detections(frame, detections)

        time.sleep(0.03)  # ~30 FPS


def main():
    logger.info("=" * 50)
    logger.info("OmniGuard - Intelligent Home Security System")
    logger.info("=" * 50)

    # Load configuration
    config = load_config()
    cam_cfg = config.get("camera", {})
    det_cfg = config.get("detection", {})
    roi_cfg = config.get("roi", {})
    engine_cfg = config.get("decision_engine", {})

    # Initialize database
    init_db()
    setup_default_admin()
    logger.info("Database initialized.")

    # Initialize camera (laptop webcam)
    camera = Camera(
        source=cam_cfg.get("source", 0),
        width=cam_cfg.get("resolution", {}).get("width", 1280),
        height=cam_cfg.get("resolution", {}).get("height", 720),
    )
    camera.start()

    # Initialize YOLOv8 detector
    detector = Detector(
        model_path=det_cfg.get("model_path", "models/omniguard_yolov8.pt"),
        confidence=det_cfg.get("confidence_threshold", 0.5),
    )
    detector.load_model()

    # Initialize face recognition
    face_recognizer = FaceRecognizer(
        faces_dir=config.get("face_recognition", {}).get("known_faces_dir", "data/faces"),
        tolerance=config.get("face_recognition", {}).get("tolerance", 0.6),
    )
    face_recognizer.load_known_faces()

    # Initialize decision engine
    roi_coords = None
    if roi_cfg.get("enabled"):
        c = roi_cfg.get("coordinates", {})
        roi_coords = [c.get("x1", 0), c.get("y1", 0), c.get("x2", 1280), c.get("y2", 720)]

    visitor_cfg = engine_cfg.get("visitor_mode", {})
    engine = DecisionEngine(
        confidence_threshold=det_cfg.get("confidence_threshold", 0.5),
        cooldown_seconds=engine_cfg.get("cooldown_seconds", 30),
        roi_coords=roi_coords,
        visitor_mode=visitor_cfg.get("enabled", False),
        visitor_cooldown=visitor_cfg.get("cooldown_seconds", 120),
    )

    # Initialize notifications
    notifier = NotificationManager()

    # Pass instances to dashboard
    set_instances(camera, detector, engine, face_recognizer)

    # Start surveillance loop in background thread
    surveillance_thread = threading.Thread(
        target=surveillance_loop,
        args=(camera, detector, face_recognizer, engine, notifier),
        kwargs={"dedup_windows": engine_cfg.get("dedup_windows")},
        daemon=True,
    )
    surveillance_thread.start()
    logger.info("Surveillance loop running in background.")

    # Start FastAPI dashboard
    dashboard_cfg = config.get("dashboard", {})
    host = dashboard_cfg.get("host", "0.0.0.0")
    port = dashboard_cfg.get("port", 8000)

    logger.info("Dashboard starting at http://%s:%d", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
