"""Unit tests for OmniGuard core modules."""

import time
import sqlite3
import tempfile
import unittest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch


# ─────────────────────────────────────────────
# Decision Engine
# ─────────────────────────────────────────────

class TestDecisionEngine(unittest.TestCase):

    def _make_engine(self, **kwargs):
        from src.decision_engine.engine import DecisionEngine
        return DecisionEngine(confidence_threshold=0.5, **kwargs)

    def _det(self, cls="person", conf=0.8, bbox=(100, 100, 300, 400)):
        return {"class": cls, "confidence": conf, "bbox": list(bbox)}

    def test_low_confidence_returns_none_threat(self):
        engine = self._make_engine()
        result = engine.evaluate(self._det(conf=0.3))
        self.assertEqual(result["threat_level"], "none")
        self.assertFalse(result["should_alert"])

    def test_outside_roi_returns_none_threat(self):
        engine = self._make_engine(roi_coords=[0, 0, 50, 50])
        result = engine.evaluate(self._det(bbox=(200, 200, 400, 400)))
        self.assertEqual(result["threat_level"], "none")

    def test_authorized_person_no_alert(self):
        engine = self._make_engine()
        face = {"name": "yawar", "authorized": True, "confidence": 0.9}
        result = engine.evaluate(self._det(cls="person"), face_result=face)
        self.assertFalse(result["should_alert"])
        self.assertEqual(result["threat_level"], "none")

    def test_unknown_person_triggers_high_alert(self):
        engine = self._make_engine()
        face = {"name": "Unknown", "authorized": False, "confidence": 0.0}
        result = engine.evaluate(self._det(cls="person"), face_result=face)
        self.assertTrue(result["should_alert"])
        self.assertEqual(result["threat_level"], "high")

    def test_fire_triggers_critical_alert(self):
        engine = self._make_engine()
        result = engine.evaluate(self._det(cls="fire", conf=0.9))
        self.assertTrue(result["should_alert"])
        self.assertEqual(result["threat_level"], "critical")

    def test_weapon_triggers_critical_alert(self):
        engine = self._make_engine()
        result = engine.evaluate(self._det(cls="weapon", conf=0.85))
        self.assertTrue(result["should_alert"])
        self.assertEqual(result["threat_level"], "critical")

    def test_roi_center_inside(self):
        engine = self._make_engine(roi_coords=[0, 0, 500, 500])
        self.assertTrue(engine.is_in_roi([100, 100, 300, 300]))

    def test_roi_center_outside(self):
        engine = self._make_engine(roi_coords=[0, 0, 50, 50])
        self.assertFalse(engine.is_in_roi([200, 200, 400, 400]))

    def test_visitor_mode_toggle(self):
        engine = self._make_engine(visitor_mode=False)
        self.assertFalse(engine.visitor_mode)
        engine.set_visitor_mode(True)
        self.assertTrue(engine.visitor_mode)

    def test_confidence_update(self):
        engine = self._make_engine()
        engine.set_confidence(0.8)
        self.assertEqual(engine.confidence_threshold, 0.8)


# ─────────────────────────────────────────────
# Event Tracker (deduplication)
# ─────────────────────────────────────────────

class TestEventTracker(unittest.TestCase):

    def _make_tracker(self):
        from src.decision_engine.event_tracker import EventTracker
        return EventTracker(dedup_windows={"person": 10, "fire": 5, "weapon": 5})

    def test_new_event_not_duplicate(self):
        tracker = self._make_tracker()
        self.assertFalse(tracker.is_duplicate("person"))

    def test_active_event_is_duplicate(self):
        tracker = self._make_tracker()
        tracker.start_event("person", det_id=1, confidence=0.8)
        self.assertTrue(tracker.is_duplicate("person"))

    def test_expired_event_not_duplicate(self):
        tracker = self._make_tracker()
        tracker.start_event("fire", det_id=2, confidence=0.9)
        # Manually expire it
        tracker.active_events["fire"]["last_seen"] = time.time() - 100
        self.assertFalse(tracker.is_duplicate("fire"))

    def test_cleanup_removes_expired(self):
        tracker = self._make_tracker()
        tracker.start_event("weapon", det_id=3, confidence=0.7)
        tracker.active_events["weapon"]["last_seen"] = time.time() - 100
        tracker.cleanup_expired()
        self.assertNotIn("weapon", tracker.active_events)

    def test_person_keyed_by_name(self):
        tracker = self._make_tracker()
        tracker.start_event("person", det_id=4, confidence=0.8, person_name="yawar")
        self.assertTrue(tracker.is_duplicate("person", person_name="yawar"))
        self.assertFalse(tracker.is_duplicate("person", person_name="Unknown"))


# ─────────────────────────────────────────────
# Database
# ─────────────────────────────────────────────

class TestDatabase(unittest.TestCase):

    def setUp(self):
        """Use a temp DB for each test."""
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()

        import src.storage.database as db
        self._orig_path = db.DB_PATH
        db.DB_PATH = Path(self.tmp.name)
        db.init_db()
        self.db = db

    def tearDown(self):
        import src.storage.database as db
        db.DB_PATH = self._orig_path
        Path(self.tmp.name).unlink(missing_ok=True)

    def test_create_and_get_admin(self):
        self.db.create_admin("testadmin", "hashed_pw")
        row = self.db.get_admin("testadmin")
        self.assertIsNotNone(row)
        self.assertEqual(row["username"], "testadmin")

    def test_get_nonexistent_admin_returns_none(self):
        self.assertIsNone(self.db.get_admin("nobody"))

    def test_log_and_get_detection(self):
        det_id = self.db.log_detection(
            detection_class="person",
            confidence=0.85,
            severity="high",
            threat_type="intrusion",
            is_authorized=False,
            person_name="Unknown",
            in_roi=True,
            bbox=[10, 20, 100, 200],
            frame_size=(1280, 720),
            evidence_path="evidence/test.jpg",
            action_taken="alert_triggered",
        )
        self.assertIsNotNone(det_id)
        rows = self.db.get_detections(limit=10)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["detection_class"], "person")

    def test_detection_filter_by_severity(self):
        self.db.log_detection("person", 0.9, severity="high")
        self.db.log_detection("fire", 0.95, severity="critical")
        rows = self.db.get_detections(severity="critical")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["detection_class"], "fire")

    def test_log_alert(self):
        det_id = self.db.log_detection("weapon", 0.88, severity="critical")
        self.db.log_alert(det_id, "weapon", "critical", "Weapon detected", "email")
        alerts = self.db.get_alerts()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["alert_type"], "weapon")

    def test_settings_set_and_get(self):
        self.db.set_setting("visitor_mode", "on")
        self.assertEqual(self.db.get_setting("visitor_mode"), "on")

    def test_settings_default(self):
        self.assertEqual(self.db.get_setting("nonexistent", "default_val"), "default_val")

    def test_add_and_delete_authorized_user(self):
        self.db.add_authorized_user("yawar", b"", "/data/faces/yawar/img.jpg")
        users = self.db.get_all_authorized_users()
        self.assertEqual(len(users), 1)
        user_id = users[0]["id"]
        self.db.delete_authorized_user(user_id)
        self.assertEqual(len(self.db.get_all_authorized_users()), 0)

    def test_detection_stats(self):
        self.db.log_detection("person", 0.8, severity="high")
        self.db.log_detection("fire", 0.9, severity="critical")
        stats = self.db.get_detection_stats()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["critical"], 1)
        self.assertEqual(stats["high"], 1)


# ─────────────────────────────────────────────
# Detector (unit — no camera needed)
# ─────────────────────────────────────────────

class TestDetector(unittest.TestCase):

    def test_weapon_model_loaded_and_detects(self):
        """Smoke test: local weapon_detector.pt wired into detect()."""
        from src.detection.detector import Detector

        fake_box = MagicMock()
        fake_box.conf = [0.75]
        fake_box.xyxy = [MagicMock()]
        fake_box.xyxy[0].tolist.return_value = [50.0, 60.0, 200.0, 300.0]

        fake_result = MagicMock()
        fake_result.boxes = [fake_box]

        fake_yolo = MagicMock()
        fake_yolo.return_value = [fake_result]

        with patch("src.detection.detector.YOLO", return_value=fake_yolo):
            detector = Detector(weapon_model_path="models/weapon_detector.pt")
            with patch("src.detection.detector.Path.exists", return_value=True):
                detector.load_model()

            self.assertIsNotNone(detector.weapon_model)
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            detections = detector._detect_weapon(frame)

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["class"], "weapon")
        self.assertAlmostEqual(detections[0]["confidence"], 0.75, places=2)
        self.assertEqual(detections[0]["bbox"], [50, 60, 200, 300])

    def test_weapon_model_missing_raises(self):
        """Missing weapon_detector.pt must raise FileNotFoundError at load time."""
        from src.detection.detector import Detector
        detector = Detector(weapon_model_path="models/nonexistent_weapon.pt")
        with patch("src.detection.detector.Path.exists", return_value=False):
            with self.assertRaises(FileNotFoundError):
                detector.load_model()

    def test_draw_detections_returns_frame(self):
        from src.detection.detector import Detector
        detector = Detector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = [{"class": "person", "confidence": 0.9, "bbox": [10, 10, 100, 200]}]
        result = detector.draw_detections(frame, detections)
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, frame.shape)

    def test_draw_detections_empty_list(self):
        from src.detection.detector import Detector
        detector = Detector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.draw_detections(frame, [])
        self.assertIsNotNone(result)

    def test_fire_model_loaded_and_detects(self):
        """Smoke test: local fire_detector.pt wired into detect()."""
        from src.detection.detector import Detector

        # Build a fake YOLO box result
        fake_box = MagicMock()
        fake_box.conf = [0.82]
        fake_box.xyxy = [MagicMock()]
        fake_box.xyxy[0].tolist.return_value = [10.0, 20.0, 100.0, 200.0]

        fake_result = MagicMock()
        fake_result.boxes = [fake_box]

        fake_yolo = MagicMock()
        fake_yolo.return_value = [fake_result]

        with patch("src.detection.detector.YOLO", return_value=fake_yolo) as mock_yolo:
            detector = Detector(fire_model_path="models/fire_detector.pt")

            # Simulate both model files existing
            with patch("src.detection.detector.Path.exists", return_value=True):
                detector.load_model()

            self.assertIsNotNone(detector.fire_model)

            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            detections = detector._detect_fire(frame)

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["class"], "fire")
        self.assertAlmostEqual(detections[0]["confidence"], 0.82, places=2)
        self.assertEqual(detections[0]["bbox"], [10, 20, 100, 200])

    def test_fire_model_missing_raises(self):
        """Missing fire_detector.pt must raise FileNotFoundError at load time."""
        from src.detection.detector import Detector
        detector = Detector(fire_model_path="models/nonexistent.pt")
        with patch("src.detection.detector.Path.exists", return_value=False):
            with self.assertRaises(FileNotFoundError):
                detector.load_model()


# ─────────────────────────────────────────────
# Notifier (unit — no real SMTP/Twilio)
# ─────────────────────────────────────────────

class TestNotifier(unittest.TestCase):

    def test_email_skips_when_unconfigured(self):
        from src.notifications.notifier import EmailNotifier
        notifier = EmailNotifier()
        notifier.username = ""
        notifier.recipient = ""
        result = notifier.send("Test", "Body")
        self.assertFalse(result)

    def test_sms_skips_when_unconfigured(self):
        from src.notifications.notifier import SMSNotifier
        notifier = SMSNotifier()
        notifier.account_sid = ""
        notifier.auth_token = ""
        result = notifier.send("Test message")
        self.assertFalse(result)

    def test_notify_returns_empty_list_when_unconfigured(self):
        from src.notifications.notifier import NotificationManager
        import os
        # Ensure no credentials in env
        for key in ("SMTP_USERNAME", "EMAIL_RECIPIENT", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN"):
            os.environ.pop(key, None)
        manager = NotificationManager()
        sent = manager.notify("Subject", "Body")
        self.assertEqual(sent, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
