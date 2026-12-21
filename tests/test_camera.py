"""Camera tests against a fake Hikvision camera. No real camera is needed."""

import io
import logging
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import src.camera.camera as cam_mod
from src.camera.camera import Camera
from src.camera.hikvision import CameraAuthError, build_url, camera_settings, check_camera, mask_url
from src.decision_engine.engine import DecisionEngine
from tests.fake_rtsp_server import FakeCamera, make_video

PASSWORD = "p@ss/w#rd:1"  # special characters on purpose


def wait_for(condition, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


class TestHikvision(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "cam.ts"
        cls.backup = Path(cls.tmp.name) / "webcam.ts"
        make_video(cls.video)
        make_video(cls.backup, width=320, height=240, seconds=60)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.server = FakeCamera(self.video, PASSWORD).start()
        self.camera = None
        for p in (
            patch.dict(os.environ, {"CAMERA_IP": "127.0.0.1", "CAMERA_RTSP_PORT": str(self.server.port),
                                    "CAMERA_USERNAME": "admin", "CAMERA_PASSWORD": PASSWORD,
                                    "CAMERA_CHANNEL": "102"}),
            patch.object(cam_mod, "RECONNECT_DELAY", 0.3),
            patch.object(cam_mod, "PRIMARY_RETRY", 1),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.log = io.StringIO()
        handler = logging.StreamHandler(self.log)
        logging.getLogger("src.camera").addHandler(handler)
        self.addCleanup(logging.getLogger("src.camera").removeHandler, handler)

    def tearDown(self):
        if self.camera:
            self.camera.stop()
        self.server.stop()
        self.assertNotIn(PASSWORD, self.log.getvalue())
        self.assertNotIn("p%40ss", self.log.getvalue())

    def test_stream_gives_new_frames(self):
        self.camera = Camera("auto")
        self.camera.start()
        seq, frame = self.camera.wait_new_frame(0, timeout=10)
        self.assertEqual(frame.shape, (360, 640, 3))
        seq2, _ = self.camera.wait_new_frame(seq, timeout=5)
        self.assertGreater(seq2, seq)

    def test_wrong_password_is_tried_only_once(self):
        os.environ["CAMERA_PASSWORD"] = "wrong"
        with self.assertRaises(CameraAuthError):
            check_camera(camera_settings())
        self.server.wrong_logins = 0
        self.camera = Camera("hikvision")
        self.camera.start()
        time.sleep(1.5)  # several reconnect periods
        self.assertFalse(self.camera.connected)
        self.assertEqual(self.server.wrong_logins, 1)

    def test_reconnects_after_cable_pull(self):
        self.camera = Camera("hikvision")
        self.camera.start()
        self.assertTrue(wait_for(lambda: self.camera.connected, 10))
        self.server.stop()
        self.assertTrue(wait_for(lambda: not self.camera.connected, 15))
        seq = self.camera._seq
        self.assertIsNone(self.camera.wait_new_frame(seq, timeout=0.2)[1])  # no stale frames
        self.server.start()
        self.assertIsNotNone(self.camera.wait_new_frame(seq, timeout=15)[1])

    def test_fallback_then_back_to_main_camera(self):
        self.server.stop()
        self.camera = Camera("hikvision", fallback=str(self.backup))
        self.camera.start()
        self.assertTrue(wait_for(lambda: self.camera.connected, 10))
        self.assertTrue(self.camera.using_fallback)
        self.server.start()
        self.assertTrue(wait_for(lambda: self.camera.connected and not self.camera.using_fallback, 15))

    def test_switch_source_keeps_running(self):
        self.camera = Camera(str(self.backup))
        self.camera.start()
        self.camera.switch_source("hikvision")
        seq = self.camera._seq
        self.assertIsNotNone(self.camera.wait_new_frame(seq, timeout=10)[1])

    def test_missing_camera_does_not_crash(self):
        self.server.stop()
        self.camera = Camera("hikvision")
        self.camera.start()
        self.assertFalse(self.camera.connected)
        self.assertTrue(wait_for(lambda: self.camera._jpeg_bytes is not None, 3))  # "offline" picture

    def test_password_is_hidden(self):
        self.assertEqual(mask_url(build_url(camera_settings())),
                         f"rtsp://***@127.0.0.1:{self.server.port}/Streaming/Channels/102")


class TestRoiScaling(unittest.TestCase):

    def test_same_place_in_any_frame_size(self):
        engine = DecisionEngine(roi_coords=[640, 360, 1280, 720])  # bottom-right quarter
        self.assertTrue(engine.is_in_roi([480, 270, 500, 290], (640, 360)))
        self.assertFalse(engine.is_in_roi([100, 100, 120, 120], (640, 360)))
        self.assertTrue(engine.is_in_roi([1900, 1000, 2000, 1100], (2560, 1440)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
