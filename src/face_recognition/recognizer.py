"""Face Recognition module for OmniGuard - DeepFace-based identity verification."""

import cv2
import logging
import numpy as np
from pathlib import Path

from deepface import DeepFace

logger = logging.getLogger(__name__)


class FaceRecognizer:
    def __init__(self, faces_dir="data/faces", tolerance=0.6):
        self.faces_dir = Path(faces_dir)
        self.tolerance = tolerance
        self.known_faces = {}  # {name: [image_paths]}

    def load_known_faces(self):
        """Load known face image paths from the faces directory.

        Expected structure:
            data/faces/
                person_name/
                    img1.jpg
                    img2.jpg
        """
        self.known_faces = {}
        self.faces_dir.mkdir(parents=True, exist_ok=True)

        for person_dir in self.faces_dir.iterdir():
            if not person_dir.is_dir():
                continue

            name = person_dir.name
            images = [
                str(p) for p in person_dir.glob("*")
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]

            if images:
                self.known_faces[name] = images

        logger.info("Loaded %d authorized user(s).", len(self.known_faces))

    def identify(self, frame, bbox=None):
        """
        Identify a person in the frame.

        Args:
            frame: BGR image (numpy array)
            bbox: Optional [x1, y1, x2, y2] to crop region

        Returns:
            {"name": str, "authorized": bool} or None if no face found
        """
        if bbox:
            x1, y1, x2, y2 = bbox
            face_img = frame[y1:y2, x1:x2]
        else:
            face_img = frame

        if face_img.size == 0:
            return None

        # Save temp image for DeepFace
        temp_path = "data/temp_face.jpg"
        cv2.imwrite(temp_path, face_img)

        for name, ref_images in self.known_faces.items():
            for ref_img in ref_images:
                try:
                    result = DeepFace.verify(
                        img1_path=temp_path,
                        img2_path=ref_img,
                        enforce_detection=False,
                        model_name="VGG-Face",
                    )
                    if result["verified"]:
                        return {"name": name, "authorized": True}
                except Exception:
                    continue

        return {"name": "Unknown", "authorized": False}
