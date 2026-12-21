"""Recorder timing/format and photo upload checks."""

import asyncio
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("SECRET_KEY", "test-only")

from fastapi import HTTPException, UploadFile
from src.dashboard.app import person_folder, save_photos
from src.decision_engine.engine import DecisionEngine
from src.recording.recorder import Recorder

FRAME = np.full((720, 1280, 3), 90, np.uint8)


def duration(path):
    cap = cv2.VideoCapture(str(path))
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return seconds


class TestRecorder(unittest.TestCase):

    def _record(self, camera_fps, **kwargs):
        """Feed 30 fake seconds; the event starts at second 15."""
        saved = []
        with tempfile.TemporaryDirectory() as tmp, patch("src.recording.recorder.time.time") as now:
            rec = Recorder(tmp, on_segment_saved=lambda p, mode, det: saved.append(
                (p.suffix, mode, det, duration(p), p.with_suffix(".jpg").exists())), **kwargs)
            for d in ("events", "continuous"):
                (Path(tmp) / d).mkdir()
            for i in range(30 * camera_fps):
                now.return_value = 1000 + i / camera_fps
                rec.push_frame(FRAME)
                if i == 15 * camera_fps:
                    rec.trigger_event(7)
            rec.stop()
        return saved

    def test_event_clip_has_real_duration_at_any_fps(self):
        for fps in (8, 25):
            with self.subTest(fps=fps):
                (suffix, mode, det, seconds, thumb), = self._record(
                    fps, mode="event", pre_event_seconds=5, post_event_seconds=6)
                self.assertEqual((suffix, mode, det, thumb), (".mp4", "event", 7, True))
                self.assertAlmostEqual(seconds, 11, delta=0.5)


class TestPhotoUpload(unittest.TestCase):

    def _upload(self, folder, filename, data):
        asyncio.run(save_photos(folder, [UploadFile(BytesIO(data), filename=filename)]))

    def test_only_real_pictures_are_saved(self):
        good = cv2.imencode(".jpg", FRAME)[1].tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "hafsa"
            for name, data in (("a.jpg", b"not a picture"), ("a.py", good), ("a.jpg", b"")):
                with self.assertRaises(HTTPException):
                    self._upload(folder, name, data)
            self.assertFalse(folder.exists())
            self._upload(folder, "../../a.jpg", good)
            self.assertEqual([p.name for p in folder.iterdir()], ["a.jpg"])

    def test_bad_person_names_are_rejected(self):
        for name in ("../x", "a/b", "", ".."):
            with self.assertRaises(HTTPException):
                person_folder(name)
        self.assertEqual(person_folder(" Hafsa Mahmood ")[0], "Hafsa Mahmood")


class TestSmokeLabel(unittest.TestCase):

    def test_smoke_is_named_smoke(self):
        det = {"class": "fire", "label": "smoke", "confidence": 0.9, "bbox": [1, 1, 9, 9]}
        self.assertEqual(DecisionEngine().evaluate(det)["reason"], "Smoke detected")
        self.assertEqual(DecisionEngine().evaluate({**det, "label": "fire"})["reason"], "Fire detected")


if __name__ == "__main__":
    unittest.main(verbosity=2)
