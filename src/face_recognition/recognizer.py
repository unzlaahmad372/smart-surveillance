"""Face Recognition module for OmniGuard - DeepFace (VGG-Face) identity verification.

Changes (Unzla's version):
  1. Pehle POORI BODY ka crop face model ko diya jata tha. Ab pehle chehra detect
     karke sirf chehra compare hota hai.
  2. Reference photos ke embeddings startup par ek baar nikal kar cache hote hain
     (pehle har check par har photo dobara process hoti thi -> bohot slow).
  3. Matching ka apna sakht threshold hai (cosine distance), DeepFace ka dheela default nahi.
  4. DeepFace/TensorFlow ek waqt mein sirf ek thread se chalta hai (lock) -> Mac par segfault se bachao.
"""

import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
import cv2
import logging
import threading
from pathlib import Path

import numpy as np
from deepface import DeepFace

logger = logging.getLogger(__name__)

# Model badalna ho to run se pehle:  export OMNIGUARD_FACE_MODEL=VGG-Face
MODEL_NAME = os.environ.get("OMNIGUARD_FACE_MODEL", "Facenet512")
DETECTOR = "yunet"  # better and faster than "opencv" on our own pictures
MAX_PHOTO_SIDE = 1280  # phone photos are 3264 px: slow and not needed
# Cosine distance: jitna chhota utna zyada match. DeepFace ka default 0.68 bohot dheela hai.
# Har model ki cosine distance ki apni scale hoti hai (DeepFace ki recommended hadd):
_DEFAULT_THRESHOLDS = {"VGG-Face": 0.40, "Facenet512": 0.35, "ArcFace": 0.68}
DISTANCE_THRESHOLD = float(os.environ.get("OMNIGUARD_FACE_THRESHOLD",
                                          _DEFAULT_THRESHOLDS.get(MODEL_NAME, 0.40)))

# DeepFace/TensorFlow ek waqt mein sirf ek thread se
_deepface_lock = threading.Lock()


def _faces(img, enforce_detection=True):
    """All faces in the picture, biggest first: [(embedding, (x, y, w, h)), ...]"""
    try:
        with _deepface_lock:
            reps = DeepFace.represent(
                img_path=img,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR,
                enforce_detection=enforce_detection,
                align=True,
            )
    except ValueError:
        return []  # chehra nahi mila
    except Exception as e:
        logger.warning("DeepFace error (%s): %s", MODEL_NAME, e)
        return []
    faces = []
    for r in reps:
        fa = r.get("facial_area", {})
        faces.append((np.array(r["embedding"], dtype=np.float32),
                      tuple(fa.get(k, 0) for k in ("x", "y", "w", "h"))))
    return sorted(faces, key=lambda f: f[1][2] * f[1][3], reverse=True)


def _embed(img, enforce_detection=True):
    """Embedding of the biggest face, or None."""
    faces = _faces(img, enforce_detection)
    return faces[0][0] if faces else None


def _owner(point, boxes):
    """Which person box does a face belong to? The head is at the top centre of its box."""
    def miss(b):
        x1, y1, x2, y2 = b
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        if not (x1 - 20 <= point[0] <= x2 + 20 and y1 - 20 <= point[1] <= y2 + 20):
            return float("inf")
        return abs(point[0] - (x1 + x2) / 2) / w + max(0, point[1] - y1) / h
    return min(range(len(boxes)), key=lambda i: miss(boxes[i]))


def _cosine_distance(a, b):
    return float(1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class FaceRecognizer:
    def __init__(self, faces_dir="data/faces", tolerance=0.6, distance_threshold=DISTANCE_THRESHOLD):
        self.faces_dir = Path(faces_dir)
        self.tolerance = tolerance  # purani config ke liye rakha hai (ab use nahi hota)
        self.distance_threshold = distance_threshold
        self.known_faces = {}  # {name: [embedding, ...]}
        self.ignored = {}  # {name: [(photo, other person), ...]} photos that show somebody else
        self._cache = {}  # {(path, time, size): embedding or None}
        self._faces_lock = threading.Lock()
        self._load_lock = threading.Lock()

    def _photo_embedding(self, path):
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if key not in self._cache:
            img = cv2.imread(str(path))
            if img is None:
                logger.warning("Photo read nahi hui: %s", path)
                return None
            scale = MAX_PHOTO_SIDE / max(img.shape[:2])
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            self._cache[key] = _embed(img)
            if self._cache[key] is None:
                logger.warning("Is photo mein chehra nahi mila, skip: %s", path)
        return self._cache[key]

    def _share(self, emb, others):
        """Part of these photos (0 to 1) that show the same face as emb."""
        if not others:
            return 0.0
        return sum(_cosine_distance(emb, o) <= self.distance_threshold for o in others) / len(others)

    def _drop_wrong_photos(self, photos):
        """Leave out photos that show another registered person (the file is not touched)."""
        faces, ignored = {}, {}
        for name, items in photos.items():
            for path, emb in items:
                own = self._share(emb, [e for p, e in items if p != path])
                other, share = max(((n, self._share(emb, [e for _, e in o])) for n, o in photos.items()
                                    if n != name), key=lambda x: x[1], default=(None, 0.0))
                if share > own:
                    ignored.setdefault(name, []).append((path.name, other))
                    logger.warning("Photo %s in folder '%s' shows %s. It is not used.", path.name, name, other)
                else:
                    faces.setdefault(name, []).append(emb)
        return faces, ignored

    def load_known_faces(self):
        with self._load_lock:
            self._load()

    def _load(self):
        photos = {}
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        for person_dir in sorted(self.faces_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            name = person_dir.name
            items = []
            for p in sorted(person_dir.glob("*")):
                if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                emb = self._photo_embedding(p)
                if emb is not None:
                    items.append((p, emb))
            photos[name] = items
        new_faces, ignored = self._drop_wrong_photos(photos)
        for name in photos:
            logger.info("Face data: %s -> %d usable photo(s)", name, len(new_faces.get(name, [])))
        with self._faces_lock:
            self.known_faces, self.ignored = new_faces, ignored
        logger.info("Loaded %d authorized user(s): %s [model=%s, threshold=%.2f]", len(new_faces), list(new_faces.keys()), MODEL_NAME, self.distance_threshold)

    def check_new_photo(self, img, name):
        """Can this picture be used to register `name`? Returns None, or the reason why not."""
        faces = _faces(img)
        if not faces:
            return "no face was found"
        if len(faces) > 1:
            return "more than one face was in the picture"
        with self._faces_lock:
            known = {n: e for n, e in self.known_faces.items()}
        shares = {n: self._share(faces[0][0], e) for n, e in known.items()}
        best = max(shares, key=shares.get, default=None)
        own = max((s for n, s in shares.items() if n.lower() == name.lower()), default=0.0)
        if best is not None and shares[best] > own:
            return f"the face is already registered as {best}"
        return None

    def usable_photos(self):
        """{name: number of photos in which a face was found}"""
        with self._faces_lock:
            return {name: len(embs) for name, embs in self.known_faces.items()}

    def shutdown(self):
        pass  # ab koi thread pool nahi hai

    def identify(self, frame, bbox=None, people=None):
        """bbox = the person to check, people = boxes of everybody in the frame. With two people
        close together the crop also shows the other face: that one must not be used."""
        with self._faces_lock:
            if not self.known_faces:
                return {"name": "Unknown", "authorized": False, "confidence": 0.0}
            snapshot = dict(self.known_faces)

        if bbox:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = frame.shape[:2]
            pad = 20
            left, top = max(0, x1 - pad), max(0, y1 - pad)
            crop = frame[top:min(h, y2 + pad), left:min(w, x2 + pad)]
        else:
            left = top = 0
            crop = frame

        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return None

        faces = _faces(crop)
        if bbox and people and len(people) > 1:
            faces = [f for f in faces if list(people[_owner(
                (left + f[1][0] + f[1][2] / 2, top + f[1][1] + f[1][3] / 2), people)]) == list(bbox)]
        emb = faces[0][0] if faces else None
        if emb is None:
            # Person dikha lekin chehra nahi (peeth, bohot door, bohot andhera)
            return {"name": "Unknown", "authorized": False, "confidence": 0.0, "face_found": False}

        best_name, best_dist = None, float("inf")
        for name, embs in snapshot.items():
            d = min(_cosine_distance(emb, e) for e in embs)
            if d < best_dist:
                best_name, best_dist = name, d

        if best_name is not None and best_dist <= self.distance_threshold:
            confidence = round(1.0 - best_dist, 3)
            logger.info("Face recognized: %s (confidence=%.3f)", best_name, confidence)
            return {"name": best_name, "authorized": True, "confidence": confidence}

        logger.info("Face not matched (closest=%s, distance=%.3f)", best_name, best_dist)
        return {"name": "Unknown", "authorized": False, "confidence": 0.0, "distance": best_dist}
