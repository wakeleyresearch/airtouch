import unittest
from pathlib import Path

import cv2
import numpy as np

from airtouch.face import DEFAULT_MODEL, Face, FaceTracker

MODEL = DEFAULT_MODEL
# One of MediaPipe's public sample photos (storage.googleapis.com/mediapipe-assets/portrait.jpg).
PHOTO = Path(__file__).resolve().parent / "fixtures" / "portrait.jpg"
FRAME = 1 / 30


@unittest.skipUnless(MODEL.exists() and PHOTO.exists(), "needs the face model and a sample photo")
class FaceTrackerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.photo = cv2.imread(str(PHOTO))

    def setUp(self):
        self.tracker = FaceTracker(MODEL)
        self.addCleanup(self.tracker.close)

    def test_finds_the_face_in_a_photo(self):
        face = self.tracker.detect(self.photo, 0.0)
        self.assertIsInstance(face, Face)
        self.assertTrue(face.sample.valid)
        self.assertLess(abs(face.sample.eye_x), 0.03)  # the subject looks at the camera
        first, second = face.eyes
        self.assertLess(first.iris[0], second.iris[0])
        for eye in face.eyes:
            for x, y in (eye.iris, eye.left, eye.right, eye.upper, eye.lower):
                self.assertTrue(0.0 < x < 1.0 and 0.0 < y < 1.0)

    def test_frame_without_a_face_gives_none(self):
        self.assertIsNone(self.tracker.detect(np.full((720, 1280, 3), 128, np.uint8), 0.0))

    def test_frames_with_the_same_time_are_accepted(self):
        for _ in range(3):
            self.assertIsNotNone(self.tracker.detect(self.photo, 1.0))

    def test_a_sudden_move_shows_up_in_the_very_next_frame(self):
        shifted = np.roll(self.photo, 20, axis=1)
        for i in range(10):
            before = self.tracker.detect(self.photo, i * FRAME).sample.x
        first = self.tracker.detect(shifted, 10 * FRAME).sample.x
        for i in range(11, 21):
            settled = self.tracker.detect(shifted, i * FRAME).sample.x
        self.assertGreater(settled - before, 1.0)  # 20 px is over a centimetre at this distance
        self.assertGreater((first - before) / (settled - before), 0.9)


if __name__ == "__main__":
    unittest.main()
