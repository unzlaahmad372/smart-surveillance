"""Camera module for OmniGuard - webcam / Hikvision RTSP capture with reconnect and fallback.

Sources:
  "auto"       Hikvision if CAMERA_IP is set in .env, otherwise the webcam
  "hikvision"  Hikvision camera from the CAMERA_* lines in .env
  "phone"      Android phone with the free "IP Webcam" app, from the PHONE_CAMERA_* lines in .env
  0, 1, ...    local webcam
  URL or file  anything else OpenCV can open
"""

import os
import time
from urllib.parse import quote
import threading
import logging

# Must be set before OpenCV opens an RTSP stream: TCP = no broken frames on Wi-Fi/LAN
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")

import cv2
import numpy as np

from src.camera.hikvision import (
    CameraAuthError, CameraConfigError, build_url, camera_settings, check_camera, mask_url, port_open,
)

logger = logging.getLogger(__name__)

RECONNECT_DELAY = 5         # seconds between attempts
FAILS_BEFORE_FALLBACK = 3   # after this many failed attempts use the webcam
PRIMARY_RETRY = 30          # while on the webcam, look for the main camera this often
OPEN_TIMEOUT_MS = 8000
READ_TIMEOUT_MS = 8000
STREAM_FPS = 20
STREAM_WIDTH = 640
STREAM_HEIGHT = 360
JPEG_QUALITY = 75


def phone_url():
    """Address of the "IP Webcam" app (Android). The app shows the IP on the phone screen."""
    ip = os.getenv("PHONE_CAMERA_IP", "").strip()
    if not ip:
        raise CameraConfigError("PHONE_CAMERA_IP is empty in .env (the IP shown by the IP Webcam app)")
    port = os.getenv("PHONE_CAMERA_PORT", "").strip() or "8080"
    user = os.getenv("PHONE_CAMERA_USERNAME", "").strip()
    password = os.getenv("PHONE_CAMERA_PASSWORD", "").strip()
    login = f"{quote(user, safe='')}:{quote(password, safe='')}@" if user else ""
    return f"http://{login}{ip}:{port}/video"


class Camera:
    def __init__(self, source=0, width=1280, height=720, fallback=None, name="Camera"):
        self.name = name
        self.source = source
        self.fallback = fallback
        self.width = width
        self.height = height
        self.cap = None
        self.connected = False
        self.using_fallback = False

        # Newest raw frame only: older frames are overwritten, never queued
        self._raw_frame = None
        self._seq = 0
        self._raw_cond = threading.Condition()

        # Pre-encoded JPEG bytes, written by the encoder thread, served by /video_feed
        self._jpeg_bytes = None
        self._jpeg_lock = threading.Lock()

        # Latest annotated frame, written by the detection pipeline
        self.latest_frame = None
        self._annotated_lock = threading.Lock()
        # Several cameras: boxes are drawn on every shown frame by overlay(small_frame, sx, sy),
        # so the video stays smooth even when detection is slower than the camera
        self.overlay = None
        self._listeners = []  # get every shown frame (640x360), e.g. the recorder

        self._stop_event = threading.Event()
        self._threads = []
        self._control_lock = threading.Lock()
        self._fails = 0
        self._primary_blocked = False  # login or .env problem: do not retry

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        """Start capture. Never raises: a missing camera is retried in the background."""
        with self._control_lock:
            self._start()

    def _start(self):
        self._stop_event = stop = threading.Event()
        # At startup one failure is enough to use the fallback
        self._fails, self._primary_blocked, self.using_fallback = FAILS_BEFORE_FALLBACK - 1, False, False
        # First attempt on the calling thread: macOS asks for webcam permission there
        self._connect()
        self._threads = [
            threading.Thread(target=self._capture_loop, args=(stop,), daemon=True, name="cam-capture"),
            threading.Thread(target=self._stream_encode_loop, args=(stop,), daemon=True, name="cam-encoder"),
        ]
        for t in self._threads:
            t.start()

    def stop(self):
        with self._control_lock:
            self._stop()

    def _stop(self):
        self._stop_event.set()
        # The capture thread releases the device itself; releasing it here while
        # that thread is inside read() can crash OpenCV.
        for t in self._threads:
            t.join(timeout=READ_TIMEOUT_MS / 1000 + 2)
        self._threads = []
        self.connected = False
        logger.info("Camera stopped.")

    def switch_source(self, source):
        """Change the main camera while the system is running."""
        with self._control_lock:
            self._stop()
            self.source = source
            with self._raw_cond:
                self._raw_frame = None
            with self._annotated_lock:
                self.latest_frame = None
            self._start()

    # ── Connecting ────────────────────────────────────────────────────────────

    def _resolve(self, source):
        """Turn a source name into something OpenCV can open."""
        if source == "auto":
            source = "hikvision" if os.getenv("CAMERA_IP", "").strip() else 0
        if source == "hikvision":
            settings = camera_settings()
            check_camera(settings)
            return build_url(settings)
        if source == "phone":
            return phone_url()
        return source

    def _open(self, source):
        """Open a source and return the capture, or raise ConnectionError."""
        target = self._resolve(source)
        if isinstance(target, str):
            # CAP_FFMPEG only: other backends print the full URL (with password) on errors
            cap = cv2.VideoCapture(target, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
            ])
        else:
            cap = cv2.VideoCapture(target)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            raise ConnectionError(f"Cannot open camera: {mask_url(target)}")
        logger.info("Camera opened (source=%s, %dx%d)", mask_url(target),
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return cap

    def _connect(self):
        """Try the main source, then the fallback once the main one failed enough."""
        if not self._primary_blocked:
            try:
                self._use(self._open(self.source), fallback=False)
                return True
            except (CameraAuthError, CameraConfigError) as e:
                self._primary_blocked = True
                logger.error("%s. Not retrying, so the camera does not lock the account. "
                             "Fix .env and restart.", e)
            except ConnectionError as e:
                self._fails += 1
                logger.warning("%s (attempt %d)", e, self._fails)

        if self.fallback is not None and self.fallback != self.source and (
                self._primary_blocked or self._fails >= FAILS_BEFORE_FALLBACK):
            try:
                self._use(self._open(self.fallback), fallback=True)
                logger.warning("Main camera is not available. Using fallback camera %s.", mask_url(self.fallback))
                return True
            except ConnectionError as e:
                logger.warning("Fallback failed: %s", e)
        self.connected = False
        return False

    def _use(self, cap, fallback):
        if self.cap:
            self.cap.release()
        self.cap = cap
        self.using_fallback = fallback
        self._fails = 0

    def _primary_back(self):
        """While on the fallback: switch back if the main camera works again."""
        if self._primary_blocked:
            return
        try:
            if self.source in ("auto", "hikvision"):
                s = camera_settings()
                if not port_open(s["ip"], s["port"], timeout=1):
                    return
            self._use(self._open(self.source), fallback=False)
            logger.info("Main camera is back.")
        except (CameraAuthError, CameraConfigError) as e:
            self._primary_blocked = True
            logger.error("%s. Staying on the fallback camera.", e)
        except ConnectionError:
            pass

    # ── Threads ───────────────────────────────────────────────────────────────

    def _capture_loop(self, stop):
        """Read continuously so the buffer stays empty and the frame is always the newest."""
        last_primary_check = time.monotonic()
        while not stop.is_set():
            if self.cap is None:
                if stop.wait(RECONNECT_DELAY):
                    break
                self._connect()
                last_primary_check = time.monotonic()
                continue

            if self.using_fallback and time.monotonic() - last_primary_check > PRIMARY_RETRY:
                self._primary_back()
                last_primary_check = time.monotonic()

            ret, frame = self.cap.read()
            if not ret or frame is None:
                self.connected = False
                logger.warning("Camera read failed. Reconnecting in %ds.", RECONNECT_DELAY)
                self.cap.release()
                self.cap = None
                continue
            with self._raw_cond:
                self._raw_frame = frame
                self._seq += 1
                self._raw_cond.notify_all()
            self.connected = True
        if self.cap:
            self.cap.release()
            self.cap = None

    def _stream_encode_loop(self, stop):
        """Encode the annotated (or raw) frame to JPEG at STREAM_FPS.

        This is the only place JPEG encoding happens; /video_feed only reads the bytes.
        """
        while not stop.is_set():
            started = time.perf_counter()
            with self._annotated_lock:
                frame = None if self.overlay else self.latest_frame
            if frame is None:
                frame = self._raw_frame
            if frame is not None:
                small = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT))
                if self.overlay and self.connected:
                    try:
                        small = self.overlay(small, STREAM_WIDTH / frame.shape[1], STREAM_HEIGHT / frame.shape[0])
                    except Exception:
                        logger.exception("Drawing boxes failed (%s)", self.name)
                for listener in self._listeners:
                    if self.connected:
                        listener(small)
            elif not self.connected:
                small = np.zeros((STREAM_HEIGHT, STREAM_WIDTH, 3), dtype=np.uint8)
            else:
                stop.wait(0.02)
                continue
            if not self.connected:  # never show an old picture as if it were live
                small = cv2.convertScaleAbs(small, alpha=0.35)
                cv2.putText(small, "CAMERA OFFLINE - RECONNECTING", (60, STREAM_HEIGHT // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                with self._jpeg_lock:
                    self._jpeg_bytes = buf.tobytes()
            stop.wait(max(0.0, 1.0 / STREAM_FPS - (time.perf_counter() - started)))

    # ── Frames ────────────────────────────────────────────────────────────────

    def read_frame(self):
        """Return a copy of the newest raw frame, or None."""
        with self._raw_cond:
            return self._raw_frame.copy() if self._raw_frame is not None else None

    def wait_new_frame(self, last_seq, timeout=1.0):
        """Wait for a frame newer than last_seq. Returns (seq, frame copy or None).

        Detection uses this so one picture is never analysed twice; otherwise a
        frozen camera could confirm a false fire/weapon alert by itself.
        """
        with self._raw_cond:
            if not self._raw_cond.wait_for(lambda: self._seq > last_seq, timeout):
                return last_seq, None
            return self._seq, self._raw_frame.copy() if self._raw_frame is not None else None

    def add_listener(self, fn):
        self._listeners.append(fn)

    def set_annotated_frame(self, frame):
        """Called by the detection pipeline to update the displayed frame."""
        with self._annotated_lock:
            self.latest_frame = frame

    def generate_frames(self):
        """MJPEG generator: serves pre-encoded bytes, no work done here."""
        while True:
            with self._jpeg_lock:
                data = self._jpeg_bytes
            if data is None:
                time.sleep(0.02)
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
            )
            time.sleep(1.0 / STREAM_FPS)

    async def generate_frames_async(self):
        """Async MJPEG generator: non-blocking, does not stall the event loop."""
        import asyncio
        interval = 1.0 / STREAM_FPS
        last_data = None
        while True:
            with self._jpeg_lock:
                data = self._jpeg_bytes
            if data is None or data is last_data:
                await asyncio.sleep(interval)
                continue
            last_data = data
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
            )
            await asyncio.sleep(interval)

    @property
    def is_opened(self):
        return self.cap is not None and self.cap.isOpened()
