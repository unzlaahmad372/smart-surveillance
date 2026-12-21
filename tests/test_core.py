"""Unit tests for OmniGuard core modules."""

import time
import sqlite3
import tempfile
import unittest
import numpy as np
from pathlib import Path
import os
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

    def test_roi_half_of_box_needed(self):
        # brother's rule (merged 21 Dec 2026): at least 50% of the box inside the ROI
        engine = self._make_engine(roi_coords=[0, 0, 100, 100])
        self.assertTrue(engine.is_in_roi([0, 0, 100, 200]))     # exactly half inside
        self.assertFalse(engine.is_in_roi([50, 50, 150, 150]))  # a quarter inside

    def test_roi_scaled_from_small_frame(self):
        # ROI is stored for 1280x720; a 640x360 box at the same place must match
        engine = self._make_engine(roi_coords=[0, 0, 640, 360])
        self.assertTrue(engine.is_in_roi([0, 0, 300, 170], frame_size=(640, 360)))
        self.assertFalse(engine.is_in_roi([330, 190, 640, 360], frame_size=(640, 360)))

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
        fake_box.cls = [0]
        fake_box.xyxy = [MagicMock()]
        fake_box.xyxy[0].tolist.return_value = [50.0, 60.0, 200.0, 300.0]

        fake_result = MagicMock()
        fake_result.boxes = [fake_box]
        fake_result.names = {0: "weapon"}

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
        fake_box.cls = [0]
        fake_box.xyxy = [MagicMock()]
        fake_box.xyxy[0].tolist.return_value = [10.0, 20.0, 100.0, 200.0]

        fake_result = MagicMock()
        fake_result.boxes = [fake_box]
        fake_result.names = {0: "fire"}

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

    def test_email_is_really_sent_with_evidence(self):
        """Full SMTP conversation is faked; message content is checked."""
        from src.notifications.notifier import EmailNotifier
        import os
        env = {"SMTP_USERNAME": "a@example.com", "SMTP_PASSWORD": "abcd efgh", "EMAIL_RECIPIENT": "b@example.com",
               "SMTP_PORT": ""}
        with tempfile.NamedTemporaryFile(suffix=".jpg") as img, patch.dict(os.environ, env), \
                patch("src.notifications.notifier.smtplib.SMTP") as smtp:
            img.write(b"\xff\xd8\xff\xe0" + b"0" * 50)
            img.flush()
            self.assertTrue(EmailNotifier().send("Fire detected", "Body", img.name))
        server = smtp.return_value.__enter__.return_value
        server.login.assert_called_once_with("a@example.com", "abcdefgh")
        msg = server.send_message.call_args[0][0]
        self.assertEqual(msg["To"], "b@example.com")
        self.assertEqual([p.get_content_type() for p in msg.get_payload()], ["text/plain", "image/jpeg"])

    def test_sms_is_off_by_default(self):
        from src.notifications.notifier import NotificationManager
        with patch("src.notifications.notifier.EmailNotifier") as email, \
                patch("src.notifications.notifier.SMSNotifier") as sms:
            email.return_value.send.return_value = True
            self.assertEqual(NotificationManager().notify("S", "B"), ["email"])
            sms.assert_not_called()

    def test_async_notify_does_not_block(self):
        from src.notifications.notifier import NotificationManager
        manager, sent = NotificationManager(), []
        with patch.object(manager, "notify", side_effect=lambda *a: time.sleep(0.5) or ["email"]):
            started = time.monotonic()
            manager.notify_async("S", "B", on_sent=sent.append)
            self.assertLess(time.monotonic() - started, 0.2)
            manager._queue.join()
        self.assertEqual(sent, [["email"]])

    def test_one_email_per_kind_in_the_cooldown_time(self):
        from src.notifications.notifier import NotificationManager
        manager, mails = NotificationManager({"email": {"cooldown_minutes": 5}}), []
        answers = [[], ["email"], ["email"], ["email"]]  # the first email fails
        with patch.object(manager, "notify", side_effect=lambda s, b, e: mails.append((s, b)) or answers.pop(0)):
            for kind in ("smoke", "smoke", "smoke", "smoke", "fire"):
                manager.notify_async(kind, "B", kind=kind)
            manager._queue.join()
            self.assertEqual([s for s, _ in mails], ["smoke", "smoke", "fire"])
            manager._last_sent["smoke"] -= 301
            manager.notify_async("smoke", "B", kind="smoke")
            manager._queue.join()
        self.assertIn("2 more alert(s)", mails[-1][1])


class TestWhatsApp(unittest.TestCase):

    def test_skipped_when_not_configured(self):
        from src.notifications.notifier import WhatsAppNotifier
        with patch.dict(os.environ, {"WHATSAPP_PHONE": "", "WHATSAPP_APIKEY": ""}), \
                patch("requests.get") as get:
            self.assertFalse(WhatsAppNotifier().send("x"))
            get.assert_not_called()

    def test_message_is_sent_and_key_never_logged(self):
        from src.notifications.notifier import NotificationManager
        env = {"WHATSAPP_PHONE": "92 300 1234567", "WHATSAPP_APIKEY": "123456", "SMTP_USERNAME": ""}
        with patch.dict(os.environ, env), patch("requests.get") as get:
            get.return_value = MagicMock(status_code=200, text="Message queued. You will receive it in a few seconds.")
            sent = NotificationManager({"whatsapp": {"enabled": True}}).notify("CRITICAL: Weapon detected", "B")
            self.assertEqual(sent, ["whatsapp"])
            params = get.call_args.kwargs["params"]
            self.assertEqual((params["phone"], params["apikey"]), ("923001234567", "123456"))
            self.assertIn("Weapon detected", params["text"])
            get.side_effect = ConnectionError("https://api.callmebot.com/whatsapp.php?apikey=123456")
            with self.assertLogs("src.notifications.notifier", "ERROR") as logs:
                self.assertEqual(NotificationManager({"whatsapp": {"enabled": True}}).notify("S", "B"), [])
            self.assertNotIn("123456", " ".join(logs.output))

    def test_wrong_key_is_not_counted_as_sent(self):
        from src.notifications.notifier import WhatsAppNotifier
        with patch.dict(os.environ, {"WHATSAPP_PHONE": "1", "WHATSAPP_APIKEY": "2"}), patch("requests.get") as get:
            get.return_value = MagicMock(status_code=200, text="APIKey is invalid.")
            self.assertFalse(WhatsAppNotifier().send("x"))


class TestWeaponSizes(unittest.TestCase):

    def test_weapon_is_looked_for_at_two_sizes_and_counted_once(self):
        from src.detection.detector import Detector
        import torch
        def result(*boxes):
            return [MagicMock(names={0: "pistol", 1: "smartphone", 2: "knife"},
                              boxes=[MagicMock(cls=[c], conf=[p], xyxy=[torch.tensor(b)]) for c, p, b in boxes])]
        near = (2, .8, [100., 100., 300., 200.])
        answers = {640: result(near, (1, .9, [400., 100., 450., 200.])),
                   1280: result((2, .85, [102., 101., 301., 199.]), (0, .78, [900., 300., 930., 330.]))}
        detector = Detector(weapon_confidence=0.75)
        detector.weapon_model = lambda frame, imgsz, **k: answers[imgsz]
        found = detector._detect_weapon(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual([(d["label"], d["confidence"]) for d in found], [("knife", .85), ("pistol", .78)])


class TestHazeFilter(unittest.TestCase):

    def test_whole_picture_smoke_needs_more_confidence(self):
        from src.detection.detector import Detector
        import torch
        def box(cls, conf, xyxy):
            return MagicMock(cls=[cls], conf=[conf], xyxy=[torch.tensor(xyxy)])
        whole, small = [0., 5., 640., 480.], [10., 10., 200., 200.]
        boxes = [box(0, .83, whole), box(0, .9, whole), box(0, .8, small), box(1, .8, whole)]
        detector = Detector(fire_confidence=0.75)
        detector.fire_model = lambda *a, **k: [MagicMock(names={0: "smoke", 1: "fire"}, boxes=boxes)]
        found = detector._detect_fire(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual([(d["label"], d["confidence"]) for d in found], [("smoke", .9), ("smoke", .8), ("fire", .8)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
