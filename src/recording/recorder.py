"""Recorder module for OmniGuard - Continuous and event-based video recording."""

import cv2
import time
import threading
import logging
from collections import deque
from pathlib import Path

logger = logging.getLogger(__name__)

STREAM_FPS = 20
FRAME_W, FRAME_H = 640, 360


def _make_writer(path: Path, fps: int, size: tuple) -> tuple:
    """Try H.264/MP4 first, fall back to XVID/AVI.
    Returns (VideoWriter, actual_path).
    """
    mp4_path = path.with_suffix(".mp4")
    writer = cv2.VideoWriter(
        str(mp4_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, size,
    )
    if writer.isOpened():
        return writer, mp4_path
    writer.release()
    # Fallback to XVID/AVI
    avi_path = path.with_suffix(".avi")
    writer = cv2.VideoWriter(
        str(avi_path),
        cv2.VideoWriter_fourcc(*"XVID"),
        fps, size,
    )
    return writer, avi_path


class Recorder:
    def __init__(self, recordings_dir="data/recordings", mode="off",
                 segment_minutes=60, retention_days=30,
                 pre_event_seconds=10, post_event_seconds=20,
                 on_segment_saved=None):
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

        # Event recording state — circular buffer of (timestamp, frame)
        buf_size = int(pre_event_seconds * STREAM_FPS)
        self._pre_buffer = deque(maxlen=buf_size)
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
        with self._lock:
            self._close_writer(self._writer, self._segment_path, "continuous")
            self._writer = None
            self._close_writer(self._event_writer, self._event_path, "event")
            self._event_writer = None

    def set_mode(self, mode: str):
        """Switch mode at runtime: 'off', 'continuous', 'event'."""
        with self._lock:
            if mode == self.mode:
                return
            self._close_writer(self._writer, self._segment_path, "continuous")
            self._writer = None
            self._close_writer(self._event_writer, self._event_path, "event")
            self._event_writer = None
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
            if self.mode == "continuous":
                self._pre_buffer.append((ts, small))  # keep buffer fresh for mode switch
                if self._writer:
                    self._writer.write(small)
            elif self.mode == "event":
                self._pre_buffer.append((ts, small))
                if self._event_writer:
                    if ts < self._event_end_time:
                        self._event_writer.write(small)
                    else:
                        self._close_writer(self._event_writer, self._event_path, "event",
                                           self._event_detection_id)
                        self._event_writer = None
                        self._event_path = None
                        self._event_detection_id = None

    def trigger_event(self, detection_id: int):
        """Called when a high/critical detection fires — starts event clip."""
        if self.mode != "event":
            return
        with self._lock:
            if self._event_writer:
                self._event_end_time = time.time() + self.post_event_seconds
                return
            path = self._make_path("events", detection_id)
            writer, actual_path = _make_writer(path, STREAM_FPS, (FRAME_W, FRAME_H))
            if not writer.isOpened():
                logger.error("Failed to open event VideoWriter: %s", actual_path)
                return
            for _, f in self._pre_buffer:
                writer.write(f)
            self._event_writer = writer
            self._event_path = actual_path
            self._event_detection_id = detection_id
            self._event_end_time = time.time() + self.post_event_seconds
            logger.info("Event recording started: %s", actual_path.name)

    # ── Internal ──────────────────────────────────────────────────────────────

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
            time.sleep(5)
            self._prune_old_recordings()

    def _open_new_segment(self):
        path = self._make_path("continuous")
        writer, actual_path = _make_writer(path, STREAM_FPS, (FRAME_W, FRAME_H))
        if not writer.isOpened():
            logger.error("Failed to open continuous VideoWriter: %s", actual_path)
            return
        self._writer = writer
        self._segment_path = actual_path
        self._segment_start = time.time()
        logger.info("New continuous segment: %s", actual_path.name)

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
        suffix = f"_det{detection_id}" if detection_id else ""
        # Extension is determined by _make_writer; use .mp4 as the stem
        return self.recordings_dir / subdir / f"rec_{ts}{suffix}.mp4"

    def _prune_old_recordings(self):
        """Delete recordings older than retention_days."""
        cutoff = time.time() - self.retention_days * 86400
        for subdir in ("continuous", "events"):
            for f in (self.recordings_dir / subdir).iterdir():
                if f.suffix.lower() not in (".avi", ".mp4"):
                    continue
                try:
                    if f.stat().st_mtime < cutoff:
                        f.unlink()
                        f.with_suffix(".jpg").unlink(missing_ok=True)
                        logger.info("Pruned old recording: %s", f.name)
                except OSError:
                    pass
