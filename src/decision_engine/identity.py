"""Decide who a person is from several face checks, not from one frame.

One blurred or turned face used to raise an "Unknown person" alert even while the
same authorized user was sitting there. People are followed by their box:
  - a name is given only after AUTH_CHECKS matches with the same user, not after one
  - a recognised user stays recognised for AUTH_HOLD seconds while the box stays in place,
    but not if a clearly different face is seen there (STRANGER_CHECKS in a row)
  - "Unknown" is reported only after several checks in a row without a match
"""

import threading
import time

AUTH_HOLD = 10.0        # seconds a recognised user is trusted without a new match
AUTH_HOLD_NO_FACE = 60.0  # longer if the same person only looks away (no other face was seen)
AUTH_CHECKS = 2         # matches with the same user needed before the name is used
AUTH_WINDOW = 3.0       # and they must come within this many seconds
STRANGER_DISTANCE = 0.5 # a face this far from every user is clearly somebody else
STRANGER_CHECKS = 5
TRACK_TIMEOUT = 3.0     # forget a person not seen for this long
SAME_PERSON_IOU = 0.3
COVERED_IOU = 0.1       # a new box without a face this close to a known user is the same user
                        # whose body is partly hidden (a phone held in front of the face)
UNKNOWN_CHECKS = 3      # face visible but not matched
UNKNOWN_SECONDS = 3.0   # and the doubt must last this long (the checks run several times a second)
NO_FACE_CHECKS = 6      # no face visible (turned away, too far)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class IdentityTracker:
    def __init__(self):
        self._tracks = []
        self._lock = threading.Lock()

    def update(self, bbox, face, now=None):
        """Return the confirmed face result, or None while it is still undecided."""
        now = time.monotonic() if now is None else now
        with self._lock:
            self._tracks = [t for t in self._tracks if now - t["seen"] <= TRACK_TIMEOUT]
            track = max(self._tracks, key=lambda t: iou(t["bbox"], bbox), default=None)
            if track is None or iou(track["bbox"], bbox) < SAME_PERSON_IOU:
                track = {"auth": None, "auth_at": 0.0, "score": 0.0, "doubt_at": now,
                         "maybe": None, "maybe_at": 0.0, "hits": 0, "strange": 0}
                if face and not face.get("face_found", True):
                    near = [t for t in self._tracks if t["auth"] and now - t["auth_at"] <= AUTH_HOLD
                            and iou(t["bbox"], bbox) >= COVERED_IOU]
                    if near:
                        track.update(auth=near[0]["auth"], auth_at=near[0]["auth_at"])
                self._tracks.append(track)
            track["bbox"], track["seen"] = bbox, now

            track["label"] = None
            if face and face["authorized"]:
                same = track["maybe"] == face["name"] and now - track["maybe_at"] <= AUTH_WINDOW
                track.update(maybe=face["name"], maybe_at=now, hits=track["hits"] + 1 if same else 1,
                             score=0.0, doubt_at=now, strange=0)
                known = track["auth"] and track["auth"]["name"] == face["name"]
                if known or track["hits"] >= AUTH_CHECKS:
                    track["label"] = face["name"]
                    track.update(auth=face, auth_at=now)
                    return face
            elif face and face.get("distance", 0.0) >= STRANGER_DISTANCE:
                track["strange"] += 1
                if track["strange"] >= STRANGER_CHECKS and track["auth"]:
                    track.update(auth=None, score=0.0, doubt_at=now)
            elif face and face.get("face_found", True):
                track["strange"] = 0
            looks_away = bool(face) and not face.get("face_found", True) and track["strange"] == 0
            hold = AUTH_HOLD_NO_FACE if looks_away else AUTH_HOLD
            if track["auth"] and now - track["auth_at"] <= hold:
                track["label"] = track["auth"]["name"]
                return track["auth"]
            track["auth"] = None
            if face and face["authorized"]:
                return None  # first match: wait for one more
            face_seen = bool(face and face.get("face_found", True))
            track["score"] += 1 / (UNKNOWN_CHECKS if face_seen else NO_FACE_CHECKS)
            if track["score"] < 1 - 1e-6 or now - track["doubt_at"] < UNKNOWN_SECONDS:
                return None
            track["label"] = "Unknown"
            return face or {"name": "Unknown", "authorized": False, "confidence": 0.0}

    def label_at(self, bbox):
        """Name to show on the live video: a user name, "Unknown", or None while checking."""
        now = time.monotonic()
        with self._lock:
            tracks = [t for t in self._tracks if now - t["seen"] <= TRACK_TIMEOUT]
            track = max(tracks, key=lambda t: iou(t["bbox"], bbox), default=None)
            if track is None or iou(track["bbox"], bbox) < SAME_PERSON_IOU:
                return None
            return track.get("label")
