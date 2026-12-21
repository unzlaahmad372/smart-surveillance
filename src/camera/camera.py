"""Camera module for OmniGuard - Video stream capture with reconnect support."""

import cv2
import time
import threading
import logging

logger = logging.getLogger(__name__)

RECONNECT_DELAY = 5
STREAM_FPS = 20
STREAM_WIDTH = 640
STREAM_HEIGHT = 360
JPEG_QUALITY = 75


class Camera:
    def __init__(self, source=0, width=1280, height=720):
        self.source = source
        self.width = width
        self.height = height
        self.cap = None
        self.connected = False

        # Raw full-res frame — written by capture thread, read by detection
        self._raw_frame = None
        self._raw_lock = threading.Lock()

        # Pre-encoded JPEG bytes — written by stream thread, served by /video_feed
        self._jpeg_bytes = None
        self._jpeg_lock = threading.Lock()

        # Latest annotated frame — written by detection pipeline
        self.latest_frame = None
        self._annotated_lock = threading.Lock()

        self._stop_event = threading.Event()

    def start(self):
        retries = 5
        for attempt in range(1, retries + 1):
            try:
                self._open()
                break
            except ConnectionError as e:
                logger.warning("Camera open attempt %d/%d failed: %s", attempt, retries, e)
                if attempt == retries:
                    logger.error("Could not open camera after %d attempts. Running without camera.", retries)
                else:
                    time.sleep(3)
        threading.Thread(target=self._capture_loop, daemon=True, name="cam-capture").start()
        threading.Thread(target=self._stream_encode_loop, daemon=True, name="cam-encoder").start()

    def _open(self):
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        # Minimize internal buffer so we always get the latest frame
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            self.connected = False
            raise ConnectionError(f"Cannot open camera: {self.source}")
        self.connected = True
        logger.info("Camera started (source=%s, %dx%d)", self.source, self.width, self.height)

    def _capture_loop(self):
        """Thread 1: Grab frames as fast as possible into _raw_frame."""
        while not self._stop_event.is_set():
            if not self.cap or not self.cap.isOpened():
                self._try_reconnect()
                continue
            ret, frame = self.cap.read()
            if not ret:
                self.connected = False
                logger.warning("Camera read failed — reconnecting in %ds.", RECONNECT_DELAY)
                self._try_reconnect()
                continue
            with self._raw_lock:
                self._raw_frame = frame
            self.connected = True
            time.sleep(0.001)  # yield to other threads, prevent 100% CPU

    def _stream_encode_loop(self):
        """Thread 2: Encode annotated (or raw) frame to JPEG at STREAM_FPS.

        This is the ONLY place JPEG encoding happens. /video_feed just reads
        the pre-encoded bytes — zero encoding on the request path.
        """
        interval = 1.0 / STREAM_FPS
        while not self._stop_event.is_set():
            t = time.perf_counter()

            # Prefer annotated frame, fall back to raw
            with self._annotated_lock:
                frame = self.latest_frame
            if frame is None:
                with self._raw_lock:
                    frame = self._raw_frame
            if frame is None:
                time.sleep(0.02)
                continue

            small = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT))
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                with self._jpeg_lock:
                    self._jpeg_bytes = buf.tobytes()

            elapsed = time.perf_counter() - t
            sleep = interval - elapsed
            if sleep > 0:
                time.sleep(sleep)

    def read_frame(self):
        """Return latest raw frame (non-blocking, instant)."""
        with self._raw_lock:
            return self._raw_frame.copy() if self._raw_frame is not None else None

    def set_annotated_frame(self, frame):
        """Called by detection pipeline to update the displayed frame."""
        with self._annotated_lock:
            self.latest_frame = frame

    async def generate_frames_async(self):
        """Async generator for MJPEG stream — non-blocking, does not stall the event loop."""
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

    def _try_reconnect(self):
        time.sleep(RECONNECT_DELAY)
        try:
            self._open()
        except ConnectionError:
            logger.warning("Reconnect failed. Will retry.")

    def stop(self):
        self._stop_event.set()
        if self.cap:
            self.cap.release()
        self.connected = False
        logger.info("Camera stopped.")

    @property
    def is_opened(self):
        return self.cap is not None and self.cap.isOpened()
