"""Several cameras at the same time: phone camera, shared alerts, settings, old database."""

import os
import socket
import sqlite3
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("SECRET_KEY", "test-only")
os.environ["OMNIGUARD_LOG_FILE"] = os.devnull  # fake alerts must not go into logs/omniguard.log

import cv2
import numpy as np

import main
import src.storage.database as db
from src.camera.camera import Camera, phone_url
from src.camera.hikvision import CameraConfigError, mask_url
from src.decision_engine.engine import DecisionEngine
from src.recording.recorder import Recorder, RecorderGroup

PERSON = {"class": "person", "confidence": 0.9, "bbox": [100, 100, 400, 700]}
SMOKE = {"class": "fire", "label": "smoke", "confidence": 0.9, "bbox": [500, 100, 700, 300]}


class FakeIPWebcam:
    """Like the Android "IP Webcam" app: an MJPEG stream at /video."""

    def __init__(self, frame=None, frames=300):
        if frame is None:
            frame = np.full((480, 640, 3), 120, np.uint8)
            cv2.putText(frame, "phone", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        jpeg = cv2.imencode(".jpg", frame)[1].tobytes()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/video":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    for _ in range(frames):
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                        time.sleep(0.03)
                except OSError:
                    pass

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


class TestPhoneCamera(unittest.TestCase):

    def test_address_and_password_hidden(self):
        with patch.dict(os.environ, {"PHONE_CAMERA_IP": ""}):
            with self.assertRaises(CameraConfigError):
                phone_url()
        env = {"PHONE_CAMERA_IP": "192.168.1.20", "PHONE_CAMERA_PORT": "", "PHONE_CAMERA_USERNAME": "me",
               "PHONE_CAMERA_PASSWORD": "a@b/c"}
        with patch.dict(os.environ, env):
            url = phone_url()
        self.assertEqual(url, "http://me:a%40b%2Fc@192.168.1.20:8080/video")
        self.assertNotIn("a%40b", mask_url(url))

    def test_pictures_come_from_the_app(self):
        app = FakeIPWebcam()
        self.addCleanup(app.stop)
        env = {"PHONE_CAMERA_IP": "127.0.0.1", "PHONE_CAMERA_PORT": str(app.port), "PHONE_CAMERA_USERNAME": ""}
        with patch.dict(os.environ, env):
            cam = Camera("phone", name="Phone")
            cam.start()
            self.addCleanup(cam.stop)
            seq, frame = cam.wait_new_frame(0, timeout=10)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape[:2], (480, 640))


class TestCameraSettings(unittest.TestCase):

    def test_list_old_style_and_names(self):
        cfg = {"cameras": [{"name": "Laptop", "source": 0}, {"name": "Phone", "source": "phone"},
                           {"name": "Hikvision", "source": "hikvision", "enabled": False}]}
        self.assertEqual([c["name"] for c in main.camera_configs(cfg)], ["Laptop", "Phone"])
        old = main.camera_configs({"camera": {"source": "auto", "fallback_source": 0}})
        self.assertEqual((old[0]["source"], old[0]["fallback_source"]), ("auto", 0))
        with self.assertRaises(SystemExit):
            main.camera_configs({"cameras": [{"name": "A", "source": 0}, {"name": "a", "source": 1}]})

    def test_recorders_follow_the_dashboard_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = RecorderGroup([Recorder(tmp, name="Laptop"), Recorder(tmp, name="Phone camera")])
            group.set_mode("event")
            group.retention_days = 7
            self.assertEqual([(r.mode, r.retention_days) for r in group.recorders], [("event", 7)] * 2)
            self.assertIn("_Phone-camera_det5", group.recorders[1]._make_path("events", 5).name)


class TestOldDatabase(unittest.TestCase):

    def test_camera_column_is_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.db"
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE detections (id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL,"
                         " detection_class TEXT NOT NULL, confidence REAL NOT NULL, max_confidence REAL NOT NULL,"
                         " severity TEXT NOT NULL DEFAULT 'info', threat_type TEXT, is_authorized INTEGER DEFAULT 0,"
                         " person_name TEXT, in_roi INTEGER DEFAULT 1, bbox_x1 INTEGER, bbox_y1 INTEGER,"
                         " bbox_x2 INTEGER, bbox_y2 INTEGER, frame_width INTEGER, frame_height INTEGER,"
                         " evidence_path TEXT, action_taken TEXT, reviewed INTEGER DEFAULT 0,"
                         " first_seen TEXT, last_seen TEXT, timestamp TEXT DEFAULT (datetime('now')))")
            conn.execute("INSERT INTO detections (event_id, detection_class, confidence, max_confidence)"
                         " VALUES ('old', 'person', 0.9, 0.9)")
            conn.commit()
            conn.close()
            with patch.object(db, "DB_PATH", path):
                db.init_db()
                db.init_db()  # twice: nothing breaks
                db.log_detection("weapon", 0.8, camera="Phone")
                rows = [(r["detection_class"], r["camera"]) for r in db.get_detections()]
        self.assertCountEqual(rows, [("person", None), ("weapon", "Phone")])


class FakeCam:
    """Gives a new picture whenever asked, like a running camera."""

    def __init__(self, name, mark):
        self.name, self.mark, self.connected, self.seq, self.overlay = name, mark, True, 0, None
        self.listeners = []

    def wait_new_frame(self, last_seq, timeout=1.0):
        time.sleep(0.005)
        self.seq += 1
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[0, 0, 0] = self.mark  # tells the fake detector which camera this picture is from
        return self.seq, frame

    def add_listener(self, fn):
        self.listeners.append(fn)


class TestTwoCameras(unittest.TestCase):

    def run_loop(self, seen, seconds=1.5):
        """seen = {camera name: detections}. Returns (log_detection calls, alert reasons)."""
        cams = [FakeCam("Laptop", 1), FakeCam("Phone", 2)]
        name_of = {c.mark: c.name for c in cams}
        frames_of = {}
        detector = MagicMock()
        detector._weapon_model_has_person.return_value = False
        detector.suppress_benign_weapons.side_effect = lambda d: d
        detector._detect_fire.return_value = []
        detector._detect_weapon.return_value = []
        def person(frame):
            name = name_of[int(frame[0, 0, 0])]
            frames_of[name] = frames_of.get(name, 0) + 1
            return [dict(d) for d in seen.get(name, []) if d["class"] == "person"]

        def fire(frame):
            return [dict(d) for d in seen.get(name_of[int(frame[0, 0, 0])], []) if d["class"] == "fire"]

        detector._detect_person.side_effect = person
        detector._detect_fire.side_effect = fire
        faces = MagicMock()
        faces.identify.return_value = {"name": "Unknown", "authorized": False, "confidence": 0.0, "distance": 0.7}
        notifier, stop, ids = MagicMock(), threading.Event(), iter(range(1, 10 ** 6))
        logged = []
        with patch.object(main, "log_detection", side_effect=lambda **k: logged.append(k) or next(ids)), \
                patch.object(main, "log_alert", return_value=1), patch.object(main, "set_alert_sent_via"), \
                patch.object(main, "update_current_detections"), patch.object(main, "console_log_enabled", return_value=False), \
                patch.object(main, "save_evidence", return_value="e.jpg"), \
                patch("src.decision_engine.identity.UNKNOWN_SECONDS", 0), \
                patch("src.decision_engine.event_tracker.update_detection"):
            t = threading.Thread(target=main.surveillance_loop,
                                 args=(cams, detector, faces, DecisionEngine(), notifier),
                                 kwargs={"stop_event": stop, "detect_every": 1}, daemon=True)
            t.start()
            time.sleep(seconds)
            stop.set()
            t.join(5)
        reasons = [c.args[0] for c in notifier.notify_async.call_args_list]
        return logged, reasons, frames_of, cams

    def test_both_cameras_are_analysed(self):
        _, _, frames_of, cams = self.run_loop({})
        self.assertGreater(frames_of.get("Laptop", 0), 10)
        self.assertGreater(frames_of.get("Phone", 0), 10)
        self.assertTrue(all(c.overlay for c in cams))  # boxes drawn on every shown frame

    def test_stranger_on_two_cameras_gives_one_alert(self):
        logged, reasons, _, _ = self.run_loop({"Laptop": [PERSON], "Phone": [PERSON]})
        self.assertEqual(len([r for r in reasons if "Unknown person" in r]), 1)
        self.assertEqual(len(logged), 1)

    def test_alert_names_the_camera(self):
        logged, reasons, _, _ = self.run_loop({"Phone": [SMOKE]})
        self.assertEqual([k["camera"] for k in logged], ["Phone"])
        self.assertEqual(reasons, ["CRITICAL: Smoke detected (Phone camera)"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
