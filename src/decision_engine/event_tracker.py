"""Event deduplication tracker for OmniGuard."""

import time
import threading
from src.storage.database import update_detection


class EventTracker:
    """Tracks active detection events for deduplication.

    One log entry per presence session — same object within the dedup
    window is treated as the same event.
    """

    def __init__(self, dedup_windows=None):
        self.dedup_windows = dedup_windows or {
            "person": 15,
            "fire": 10,
            "weapon": 10,
        }
        self.active_events = {}
        self._lock = threading.Lock()

    def _event_key(self, detection_class, person_name=None):
        if detection_class == "person" and person_name:
            return f"{detection_class}:{person_name}"
        return detection_class

    def is_duplicate(self, detection_class, person_name=None):
        key = self._event_key(detection_class, person_name)
        with self._lock:
            event = self.active_events.get(key)
            if event is None:
                return False
            window = self.dedup_windows.get(detection_class, 15)
            return (time.time() - event["last_seen"]) < window

    def start_event(self, detection_class, det_id, confidence, person_name=None, evidence_path=None):
        key = self._event_key(detection_class, person_name)
        with self._lock:
            self.active_events[key] = {
                "det_id": det_id,
                "max_confidence": confidence,
                "last_seen": time.time(),
                "evidence_path": evidence_path,
            }

    def update_event(self, detection_class, confidence, person_name=None, evidence_path=None):
        key = self._event_key(detection_class, person_name)
        with self._lock:
            event = self.active_events.get(key)
            if event is None:
                return None
            event["last_seen"] = time.time()
            new_evidence = None
            if confidence > event["max_confidence"]:
                event["max_confidence"] = confidence
                new_evidence = evidence_path
            det_id = event["det_id"]
        update_detection(det_id, confidence, new_evidence)
        return det_id

    def cleanup_expired(self):
        now = time.time()
        with self._lock:
            expired = [
                key for key, ev in self.active_events.items()
                if (now - ev["last_seen"]) > self.dedup_windows.get(key.split(":")[0], 15)
            ]
            for key in expired:
                del self.active_events[key]
