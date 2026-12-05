"""Face tracking with MediaPipe's face landmarker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .features import BlinkGate, EyePoints, GazeSample, eye_points, gaze_sample

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# In video mode the landmarker smooths its landmarks over time, judging speed
# from the timestamps it is given. That smoothing holds small eye movements
# back by a few tenths of a second, and calming the pointer is the gaze
# pointer's job. Stamping every frame this long after the previous one makes
# the smoothing pass each frame through unchanged, while tracking stays on.
_FRAME_STEP_MS = 100_000


@dataclass(frozen=True)
class Face:
    """One tracked face: its gaze measurements, and the eye points a preview
    draws (the eye nearer the left edge of the camera image first)."""

    sample: GazeSample
    eyes: tuple[EyePoints, EyePoints]


class FaceTracker:
    def __init__(self, model: Path) -> None:
        # Imported here because it takes seconds; --help and the pure-logic
        # tests should not pay for it.
        import mediapipe as mp

        self._mp = mp
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,  # for the head pose
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._stamp_ms = 0
        self._gate = BlinkGate()

    def detect(self, frame_bgr: np.ndarray, t: float) -> Face | None:
        """Find a face in a BGR camera frame taken at monotonic time `t` (seconds)."""
        mp = self._mp
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._stamp_ms += _FRAME_STEP_MS
        result = self._landmarker.detect_for_video(image, self._stamp_ms)
        if not result.face_landmarks:
            return None
        landmarks = [(p.x, p.y) for p in result.face_landmarks[0]]
        height, width = frame_bgr.shape[:2]
        sample = gaze_sample(landmarks, result.facial_transformation_matrixes[0], (width, height))
        return Face(sample=self._gate(sample, t), eyes=eye_points(landmarks))

    def close(self) -> None:
        self._landmarker.close()
