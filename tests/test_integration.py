"""Integration tests for OmniGuard — full pipeline: detection → decision → DB → notification."""

import time
import tempfile
import unittest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch


class TestSurveillancePipeline(unittest.TestCase):
    """End-to-end pipeline: Detector → DecisionEngine → Database → Notifier."""

    def setUp(self):
        # Temp DB
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        import src.storage.database as db
        self._orig_path = db.DB_PATH
        db.DB_PATH = Path(self.tmp.name)
        db.init_db()
        self.db = db

        # Blank frame
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def tearDown(self):
        import src.storage.database as db
        db.DB_PATH = self._orig_path
        Path(self.tmp.name).unlink(missing_ok=True)

    def _make_engine(self, visitor_mode=False):
        from src.decision_engine.engine import DecisionEngine
        return DecisionEngine(confidence_threshold=0.5, visitor_mode=visitor_mode)

    def _make_tracker(self):
        from src.decision_engine.event_tracker import EventTracker
        return EventTracker(dedup_windows={"person": 10, "fire": 5, "weapon": 5})

    # ── Unknown person → high alert → logged to DB ───────────────────────────

    def test_unknown_person_logged_and_alerted(self):
        engine = self._make_engine()
        tracker = self._make_tracker()

        detection = {"class": "person", "confidence": 0.85, "bbox": [10, 10, 200, 400]}
        face_result = {"name": "Unknown", "authorized": False, "confidence": 0.0}

        decision = engine.evaluate(detection, face_result)
        self.assertTrue(decision["should_alert"])
        self.assertEqual(decision["threat_level"], "high")

        self.assertFalse(tracker.is_duplicate("person", "Unknown"))
        det_id = self.db.log_detection(
            "person", 0.85, severity="high", threat_type="intrusion",
            is_authorized=False, person_name="Unknown",
        )
        tracker.start_event("person", det_id, 0.85, "Unknown")
        self.db.log_alert(det_id, "person", "high", decision["reason"], "email")

        detections = self.db.get_detections()
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["severity"], "high")

        alerts = self.db.get_alerts()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["detection_id"], det_id)

    # ── Authorized person → no alert, no DB entry ────────────────────────────

    def test_authorized_person_not_alerted(self):
        engine = self._make_engine()
        detection = {"class": "person", "confidence": 0.9, "bbox": [10, 10, 200, 400]}
        face_result = {"name": "yawar", "authorized": True, "confidence": 0.95}

        decision = engine.evaluate(detection, face_result)
        self.assertFalse(decision["should_alert"])
        self.assertEqual(decision["threat_level"], "none")

    # ── Fire → critical alert → logged ───────────────────────────────────────

    def test_fire_detection_critical_and_logged(self):
        engine = self._make_engine()
        tracker = self._make_tracker()

        detection = {"class": "fire", "confidence": 0.92, "bbox": [0, 0, 300, 300]}
        decision = engine.evaluate(detection)

        self.assertTrue(decision["should_alert"])
        self.assertEqual(decision["threat_level"], "critical")
        self.assertFalse(tracker.is_duplicate("fire"))

        det_id = self.db.log_detection("fire", 0.92, severity="critical", threat_type="fire_hazard")
        tracker.start_event("fire", det_id, 0.92)
        self.db.log_alert(det_id, "fire", "critical", "Fire detected", "email,sms")

        self.assertTrue(tracker.is_duplicate("fire"))
        self.assertEqual(len(self.db.get_detections(severity="critical")), 1)

    # ── Weapon → critical alert → logged ─────────────────────────────────────

    def test_weapon_detection_critical_and_logged(self):
        engine = self._make_engine()
        detection = {"class": "weapon", "confidence": 0.88, "bbox": [50, 50, 150, 250]}
        decision = engine.evaluate(detection)

        self.assertTrue(decision["should_alert"])
        self.assertEqual(decision["threat_level"], "critical")

        det_id = self.db.log_detection("weapon", 0.88, severity="critical", threat_type="armed_threat")
        alerts_before = len(self.db.get_alerts())
        self.db.log_alert(det_id, "weapon", "critical", "Weapon detected", "sms")
        self.assertEqual(len(self.db.get_alerts()), alerts_before + 1)

    # ── Visitor mode → unknown person suppressed ─────────────────────────────

    def test_visitor_mode_suppresses_unknown_person(self):
        engine = self._make_engine(visitor_mode=True)
        detection = {"class": "person", "confidence": 0.8, "bbox": [10, 10, 200, 400]}
        face_result = {"name": "Unknown", "authorized": False, "confidence": 0.0}

        decision = engine.evaluate(detection, face_result)
        self.assertFalse(decision["should_alert"])
        self.assertEqual(decision["threat_level"], "low")

    # ── Deduplication prevents double alerts ─────────────────────────────────

    def test_deduplication_prevents_double_alert(self):
        engine = self._make_engine()
        tracker = self._make_tracker()

        detection = {"class": "weapon", "confidence": 0.9, "bbox": [50, 50, 150, 250]}
        decision = engine.evaluate(detection)
        self.assertTrue(decision["should_alert"])

        det_id = self.db.log_detection("weapon", 0.9, severity="critical")
        tracker.start_event("weapon", det_id, 0.9)

        # Second identical detection within window
        self.assertTrue(tracker.is_duplicate("weapon"))
        # No second alert should be logged
        alerts_before = len(self.db.get_alerts())
        # Simulate: duplicate check passes, so we skip logging
        if not tracker.is_duplicate("weapon"):
            self.db.log_alert(det_id, "weapon", "critical", "Weapon detected", "email")
        self.assertEqual(len(self.db.get_alerts()), alerts_before)

    # ── ROI rejection → nothing logged ───────────────────────────────────────

    def test_outside_roi_not_logged(self):
        from src.decision_engine.engine import DecisionEngine
        engine = DecisionEngine(confidence_threshold=0.5, roi_coords=[0, 0, 100, 100])
        detection = {"class": "person", "confidence": 0.9, "bbox": [300, 300, 500, 500]}
        decision = engine.evaluate(detection)
        self.assertFalse(decision["should_alert"])
        self.assertEqual(decision["threat_level"], "none")

    # ── Notification skipped when unconfigured ────────────────────────────────

    def test_notification_skipped_when_unconfigured(self):
        import os
        for key in ("SMTP_USERNAME", "EMAIL_RECIPIENT", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN"):
            os.environ.pop(key, None)
        from src.notifications.notifier import NotificationManager
        manager = NotificationManager()
        sent = manager.notify("Test alert", "Body text")
        self.assertEqual(sent, [])

    # ── Detection stats aggregate correctly ──────────────────────────────────

    def test_detection_stats_aggregate(self):
        self.db.log_detection("person", 0.8, severity="high")
        self.db.log_detection("fire",   0.9, severity="critical")
        self.db.log_detection("weapon", 0.85, severity="critical")

        stats = self.db.get_detection_stats()
        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["critical"], 2)
        self.assertEqual(stats["high"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
