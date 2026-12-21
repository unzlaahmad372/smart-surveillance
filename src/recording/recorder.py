"""Recorder module for OmniGuard - Continuous and event-based video recording."""

import cv2
import re
import time
import threading
import logging
from collections import deque
from pathlib import Path

logger = logging.getLogger(__name__)

FOURCC = cv2.VideoWriter_fourcc(*"avc1")  # H.264 in .mp4: plays in every browser
STREAM_FPS = 20
FRAME_W, FRAME_H = 640, 360


class _Clip:
    """Video file with a fixed frame rate. Frames are repeated or dropped by their
    time, so one real second is always one second of video at any camera FPS."""

    def __init__(self, path):
        self.path = path
        self._writer = cv2.VideoWriter(str(path), FOURCC, STREAM_FPS, (FRAME_W, FRAME_H))
        self._start = None
        self._written = 0

    def is_open(self):
        return self._writer.isOpened()

    def write(self, ts, frame):
        if self._start is None:
            self._start = ts
        due = int((ts - self._start) * STREAM_FPS) + 1 - self._written
        if due > 2 * STREAM_FPS:  # camera was offline: skip the gap
            self._start += (due - 1) / STREAM_FPS
            due = 1
        for _ in range(due):
            self._writer.write(frame)
            self._written += 1

    def release(self):
        self._writer.release()


class Recorder:
    def __init__(self, recordings_dir="data/recordings", mode="off",
                 segment_minutes=60, retention_days=30,
                 pre_event_seconds=10, post_event_seconds=20,
                 on_segment_saved=None, name=""):
        self.name = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")  # camera name in the file name
        self.recordings_dir = Path(recordings_dir)
        self.mode = mode                          # "off" | "continuous" | "event"
        self.segment_minutes = segment_minutes
        self.retention_days = retention_days
        self.pre_event_seconds = pre_event_seconds
        self.post_event_seconds = post_event_seconds
        self.on_segment_saved = on_segment_saved  # callback(path, mode, detection_id)

        self._stop = threading.Event()
        self._lock = threading.Lock()

        # Continuous recording state
        self._writer = None
        self._segment_path = None
        self._segment_start = None

        # Event recording state: (timestamp, frame) of the last pre_event_seconds
        self._pre_buffer = deque()
        self._event_writer = None
        self._event_path = None
        self._event_detection_id = None
        self._event_end_time = None   # wall time to stop event recording

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self):
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        (self.recordings_dir / "continuous").mkdir(exist_ok=True)
        (self.recordings_dir / "events").mkdir(exist_ok=True)
        if self.mode == "continuous":
            with self._lock:
                self._open_new_segment()
        threading.Thread(target=self._run, daemon=True, name="recorder").start()
        logger.info("Recorder started (mode=%s)", self.mode)

    def stop(self):
        self._stop.set()
        self._finish_event_if_due(force=True)
        with self._lock:
            self._close_writer(self._writer, self._segment_path, "continuous")
            self._writer = None

    def set_mode(self, mode: str):
        """Switch mode at runtime: 'off', 'continuous', 'event'."""
        if mode == self.mode:
            return
        self._finish_event_if_due(force=True)
        with self._lock:
            self._close_writer(self._writer, self._segment_path, "continuous")
            self._writer = None
            self.mode = mode
            if mode == "continuous":
                self._open_new_segment()
        logger.info("Recorder mode changed to: %s", mode)

    def push_frame(self, frame):
        """Called by surveillance loop for every annotated frame."""
        if self.mode == "off":
            return
        small = cv2.resize(frame, (FRAME_W, FRAME_H))
        ts = time.time()
        with self._lock:
            self._pre_buffer.append((ts, small))
            while ts - self._pre_buffer[0][0] > self.pre_event_seconds:
                self._pre_buffer.popleft()
            if self.mode == "continuous" and self._writer:
                self._writer.write(ts, small)
            elif self.mode == "event" and self._event_writer and ts < self._event_end_time:
                self._event_writer.write(ts, small)
        self._finish_event_if_due()

    def trigger_event(self, detection_id: int):
        """Called when a high/critical detection fires — starts event clip."""
        if self.mode != "event":
            return
        with self._lock:
            if self._event_writer:
                # Extend end time if another event fires during recording
                self._event_end_time = time.time() + self.post_event_seconds
                return
            path = self._make_path("events", detection_id)
            writer = _Clip(path)
            if not writer.is_open():
                logger.error("Failed to open event VideoWriter: %s", path)
                return
            # Flush pre-event buffer
            for ts, f in self._pre_buffer:
                writer.write(ts, f)
            self._event_writer = writer
            self._event_path = path
            self._event_detection_id = detection_id
            self._event_end_time = time.time() + self.post_event_seconds
            logger.info("Event recording started: %s", path.name)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _finish_event_if_due(self, force=False):
        with self._lock:
            if self._event_writer and (force or time.time() >= self._event_end_time):
                self._close_writer(self._event_writer, self._event_path, "event", self._event_detection_id)
                self._event_writer = self._event_path = self._event_detection_id = None

    def _run(self):
        """Background thread: manages continuous segment rotation + pruning."""
        while not self._stop.is_set():
            with self._lock:
                mode = self.mode
            if mode == "continuous":
                with self._lock:
                    if self._writer is None:
                        self._open_new_segment()
                    elif time.time() - self._segment_start >= self.segment_minutes * 60:
                        self._close_writer(self._writer, self._segment_path, "continuous")
                        self._open_new_segment()
            self._finish_event_if_due()  # also when the camera is offline
            self._stop.wait(5)
            self._prune_old_recordings()

    def _open_new_segment(self):
        path = self._make_path("continuous")
        writer = _Clip(path)
        if not writer.is_open():
            logger.error("Failed to open continuous VideoWriter: %s", path)
            return
        self._writer = writer
        self._segment_path = path
        self._segment_start = time.time()
        logger.info("New continuous segment: %s", path.name)

    def _close_writer(self, writer, path, mode, detection_id=None):
        if writer is None:
            return
        writer.release()
        if path and path.exists() and path.stat().st_size > 0:
            logger.info("Segment saved: %s (%.1f MB)", path.name, path.stat().st_size / 1e6)
            self._save_thumbnail(path)
            if self.on_segment_saved:
                self.on_segment_saved(path, mode, detection_id)
        elif path:
            path.unlink(missing_ok=True)

    def _save_thumbnail(self, video_path):
        """Extract middle frame from video and save as thumbnail."""
        try:
            cap = cv2.VideoCapture(str(video_path))
            total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
            ret, frame = cap.read()
            cap.release()
            if ret:
                thumb_path = video_path.with_suffix(".jpg")
                cv2.imwrite(str(thumb_path), frame)
        except Exception as e:
            logger.debug("Thumbnail generation failed: %s", e)

    def _make_path(self, subdir, detection_id=None):
        ts = time.strftime("%Y%m%d_%H%M%S")
        suffix = (f"_{self.name}" if self.name else "") + (f"_det{detection_id}" if detection_id else "")
        return self.recordings_dir / subdir / f"rec_{ts}{suffix}.mp4"

    def _prune_old_recordings(self):
        """Delete recordings older than retention_days."""
        cutoff = time.time() - self.retention_days * 86400
        for subdir in ("continuous", "events"):
            for f in (self.recordings_dir / subdir).glob("rec_*"):
                if f.suffix not in (".mp4", ".avi"):
                    continue
                try:
                    if f.stat().st_mtime < cutoff:
                        f.unlink()
                        f.with_suffix(".jpg").unlink(missing_ok=True)  # orphaned thumbnail
                        logger.info("Pruned old recording: %s", f.name)
                except OSError:
                    pass


class RecorderGroup:
    """One recorder per camera, controlled together from the dashboard."""

    def __init__(self, recorders):
        self.recorders = list(recorders)

    @property
    def mode(self):
        return self.recorders[0].mode if self.recorders else "off"

    def set_mode(self, mode):
        for r in self.recorders:
            r.set_mode(mode)

    @property
    def retention_days(self):
        return self.recorders[0].retention_days if self.recorders else 30

    @retention_days.setter
    def retention_days(self, days):
        for r in self.recorders:
            r.retention_days = days

    def start(self):
        for r in self.recorders:
            r.start()

    def stop(self):
        for r in self.recorders:
            r.stop()
