import unittest
from unittest.mock import patch

from src.decision_engine.identity import IdentityTracker

ME = {"name": "unzila", "authorized": True, "confidence": 0.85}
UNKNOWN = {"name": "Unknown", "authorized": False, "confidence": 0.0}
NO_FACE = {**UNKNOWN, "face_found": False}
BOX, OTHER = [100, 50, 300, 350], [400, 50, 600, 350]


class TestIdentity(unittest.TestCase):

    def run_checks(self, faces, box=BOX, tracker=None, start=0.0, step=0.5):
        tracker = tracker or IdentityTracker()
        return tracker, [tracker.update(box, f, start + i * step) for i, f in enumerate(faces)]

    def test_one_bad_frame_does_not_make_user_unknown(self):
        _, out = self.run_checks([ME, ME, UNKNOWN, UNKNOWN, UNKNOWN, NO_FACE, ME])
        self.assertIsNone(out[0])
        self.assertTrue(all(o["authorized"] for o in out[1:]))

    def test_real_stranger_is_reported_after_three_checks(self):
        _, out = self.run_checks([UNKNOWN] * 4, step=1.5)
        self.assertEqual([o and o["name"] for o in out], [None, None, "Unknown", "Unknown"])

    def test_person_without_visible_face_is_reported_later(self):
        _, out = self.run_checks([NO_FACE] * 6, step=0.7)
        self.assertEqual([o is None for o in out], [True] * 5 + [False])

    def test_stranger_next_to_user_is_still_reported(self):
        tracker, _ = self.run_checks([ME, ME], step=0.1)
        _, out = self.run_checks([UNKNOWN] * 3, OTHER, tracker, 0.1, step=1.6)
        self.assertFalse(out[-1]["authorized"])

    def test_fast_checks_do_not_report_at_once(self):
        _, out = self.run_checks([UNKNOWN] * 10, step=0.1)
        self.assertEqual(out[:10], [None] * 10)

    def test_live_label(self):
        tracker = IdentityTracker()
        tracker.update(BOX, UNKNOWN)
        self.assertIsNone(tracker.label_at(BOX))  # still checking
        tracker.update(BOX, ME)
        self.assertIsNone(tracker.label_at(BOX))  # one match is not enough
        tracker.update(BOX, ME)
        self.assertEqual(tracker.label_at(BOX), "unzila")
        with patch("src.decision_engine.identity.UNKNOWN_SECONDS", 0):
            for _ in range(3):
                tracker.update(OTHER, UNKNOWN)
        self.assertEqual(tracker.label_at(OTHER), "Unknown")
        self.assertEqual(tracker.label_at(BOX), "unzila")

    def test_trust_ends_if_another_person_takes_the_place(self):
        tracker, _ = self.run_checks([ME, ME], step=0.1)
        _, out = self.run_checks([UNKNOWN] * 30, BOX, tracker, 0.5)  # 15 seconds
        self.assertTrue(out[0]["authorized"])
        self.assertFalse(out[-1]["authorized"])

    def test_clearly_different_face_loses_the_name_at_once(self):
        """20 Dec 2026: Rafey stood where Unzila had been and was shown as Unzila."""
        far = {**UNKNOWN, "distance": 0.6}
        tracker, _ = self.run_checks([ME, ME], step=0.1)
        _, out = self.run_checks([far] * 30, BOX, tracker, 0.2, step=0.2)
        self.assertEqual([o["name"] for o in out[:4]], ["unzila"] * 4)
        self.assertEqual(out[4:15], [None] * 11)
        self.assertEqual(out[-1]["name"], "Unknown")

    def test_user_who_looks_away_is_not_reported(self):
        tracker, _ = self.run_checks([ME, ME], step=0.1)
        _, out = self.run_checks([NO_FACE] * 100, BOX, tracker, 0.2, step=1.0)
        self.assertTrue(all(o and o["authorized"] for o in out[:60]))
        self.assertFalse(out[-1]["authorized"])  # but not trusted for ever

    def test_user_behind_a_phone_is_not_reported(self):
        """21 Dec 2026: a phone held in front of the face changed the box; she became "Unknown"."""
        tracker, _ = self.run_checks([ME, ME], step=0.1)
        covered = [180, 250, 330, 400]  # overlaps the old box only a little (iou 0.17)
        _, out = self.run_checks([NO_FACE] * 20, covered, tracker, 0.3, step=0.5)
        self.assertTrue(all(o and o["authorized"] for o in out))

    def test_faceless_stranger_far_from_user_is_still_reported(self):
        tracker, _ = self.run_checks([ME, ME], step=0.1)
        _, out = self.run_checks([NO_FACE] * 8, OTHER, tracker, 0.3, step=0.7)
        self.assertFalse(out[-1]["authorized"])

    def test_single_wrong_match_does_not_give_a_name(self):
        far = {**UNKNOWN, "distance": 0.6}
        _, out = self.run_checks([far, far, ME, far, far, far, far], step=0.2)
        self.assertEqual(out, [None] * 7)

    def test_name_changes_after_two_matches_with_another_user(self):
        other = {**ME, "name": "Rafey"}
        _, out = self.run_checks([ME, ME, other, other], step=0.2)
        self.assertEqual([o and o["name"] for o in out], [None, "unzila", "unzila", "Rafey"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
