"""Face Recognition module for OmniGuard - DeepFace-based identity verification."""

import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import cv2
import logging
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from deepface import DeepFace

logger = logging.getLogger(__name__)

_thread_local = threading.local()


def _get_temp_path():
    if not hasattr(_thread_local, "temp_path"):
        tid = threading.get_ident()
        _thread_local.temp_path = f"data/temp_face_{tid}.jpg"
    return _thread_local.temp_path


class FaceRecognizer:
    def __init__(self, faces_dir="data/faces", tolerance=0.6):
        self.faces_dir = Path(faces_dir)
        self.tolerance = tolerance
        self.known_faces = {}
        self._faces_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="deepface")

    def load_known_faces(self):
        new_faces = {}
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        for person_dir in self.faces_dir.iterdir():
            if not person_dir.is_dir():
                continue
            name = person_dir.name
            images = [str(p) for p in person_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
            if images:
                new_faces[name] = images
        with self._faces_lock:
            self.known_faces = new_faces
        logger.info("Loaded %d authorized user(s): %s", len(new_faces), list(new_faces.keys()))

    def shutdown(self):
        self._executor.shutdown(wait=False, cancel_futures=True)

    def identify(self, frame, bbox=None):
        with self._faces_lock:
            if not self.known_faces:
                return {"name": "Unknown", "authorized": False, "confidence": 0.0}
            known_faces_snapshot = dict(self.known_faces)

        if bbox:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = frame.shape[:2]
            pad = 20
            face_img = frame[max(0,y1-pad):min(h,y2+pad), max(0,x1-pad):min(w,x2+pad)]
        else:
            face_img = frame

        if face_img.size == 0 or face_img.shape[0] < 20 or face_img.shape[1] < 20:
            return None

        temp_path = _get_temp_path()
        cv2.imwrite(temp_path, face_img)

        def _verify(name, ref_img):
            try:
                result = DeepFace.verify(
                    img1_path=temp_path,
                    img2_path=ref_img,
                    enforce_detection=False,
                    model_name="VGG-Face",
                    distance_metric="cosine",
                )
                return name, result.get("distance", 1.0), result["verified"]
            except Exception as e:
                logger.debug("DeepFace error comparing with %s: %s", ref_img, e)
                return name, 1.0, False
            finally:
                Path(temp_path).unlink(missing_ok=True)

        # Submit all comparisons in parallel
        futures = {
            self._executor.submit(_verify, name, ref_img): (name, ref_img)
            for name, refs in known_faces_snapshot.items()
            for ref_img in refs
        }

        best_match, best_distance = None, float("inf")
        for future in as_completed(futures):
            name, distance, verified = future.result()
            if verified and distance < best_distance:
                best_distance = distance
                best_match = name

        Path(temp_path).unlink(missing_ok=True)

        if best_match:
            confidence = round(1.0 - best_distance, 3)
            logger.info("Face recognized: %s (confidence=%.3f)", best_match, confidence)
            return {"name": best_match, "authorized": True, "confidence": confidence}

        return {"name": "Unknown", "authorized": False, "confidence": 0.0}
