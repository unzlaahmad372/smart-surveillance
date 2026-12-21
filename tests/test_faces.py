"""Which face belongs to whom: wrong photos, two people in one frame, new photos."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import src.face_recognition.recognizer as rec

A, B, C = np.eye(3, dtype=np.float32)  # three different faces
FRAME = np.zeros((720, 1280, 3), np.uint8)


class TestFaces(unittest.TestCase):

    def test_photo_of_another_person_is_not_used(self):
        r = rec.FaceRecognizer()
        photos = {"Rafey": [(Path(f"r{i}"), B) for i in range(5)] + [(Path("wrong1"), A), (Path("wrong2"), A)],
                  "unzila": [(Path(f"u{i}"), A) for i in range(4)] + [(Path("profile"), C)]}
        faces, ignored = r._drop_wrong_photos(photos)
        self.assertEqual((len(faces["Rafey"]), len(faces["unzila"])), (5, 5))
        self.assertEqual(ignored, {"Rafey": [("wrong1", "unzila"), ("wrong2", "unzila")]})

    def test_face_of_the_neighbour_is_not_used(self):
        """The bigger face in front is inside the box of the man behind."""
        r = rec.FaceRecognizer()
        r.known_faces = {"unzila": [A], "Rafey": [B]}
        man, woman = [0, 40, 800, 720], [600, 300, 1280, 720]
        faces = [(A, (780, 330, 200, 220)), (B, (340, 60, 110, 130))]  # in the whole picture
        def fake(crop, *a):
            left, top = (0, 20) if crop.shape[1] == 820 else (580, 280)
            return [(e, (x - left, y - top, w, h)) for e, (x, y, w, h) in faces
                    if x >= left and y >= top]
        with patch.object(rec, "_faces", side_effect=fake):
            self.assertEqual(r.identify(FRAME, man)["name"], "unzila")  # the old mistake
            self.assertEqual(r.identify(FRAME, man, [man, woman])["name"], "Rafey")
            self.assertEqual(r.identify(FRAME, woman, [man, woman])["name"], "unzila")

    def test_new_photo_must_show_only_this_person(self):
        r = rec.FaceRecognizer()
        r.known_faces = {"unzila": [A]}
        box = (0, 0, 50, 50)
        for faces, name, ok in (([], "Rafey", False), ([(A, box), (B, box)], "Rafey", False),
                                ([(A, box)], "Rafey", False), ([(A, box)], "Unzila", True), ([(B, box)], "Rafey", True)):
            with patch.object(rec, "_faces", return_value=faces):
                self.assertEqual(r.check_new_photo(FRAME, name) is None, ok)


if __name__ == "__main__":
    unittest.main(verbosity=2)
