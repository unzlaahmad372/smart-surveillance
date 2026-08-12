"""Camera module for OmniGuard - Video stream capture."""

import cv2
import logging

logger = logging.getLogger(__name__)


class Camera:
    def __init__(self, source=0, width=1280, height=720):
        self.source = source
        self.width = width
        self.height = height
        self.cap = None

    def start(self):
        """Start the camera stream."""
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        if not self.cap.isOpened():
            logger.error("Failed to open camera source: %s", self.source)
            raise ConnectionError(f"Cannot open camera: {self.source}")

        logger.info("Camera started (source=%s, %dx%d)", self.source, self.width, self.height)

    def read_frame(self):
        """Read a single frame. Returns frame or None."""
        if self.cap is None or not self.cap.isOpened():
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def generate_frames(self):
        """Generator that yields JPEG-encoded frames (for streaming)."""
        while True:
            frame = self.read_frame()
            if frame is None:
                break
            _, buffer = cv2.imencode(".jpg", frame)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

    def stop(self):
        """Release the camera."""
        if self.cap:
            self.cap.release()
            logger.info("Camera stopped.")

    @property
    def is_opened(self):
        return self.cap is not None and self.cap.isOpened()
