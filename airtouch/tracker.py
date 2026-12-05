"""Hand tracking with MediaPipe's hand landmarker."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .gesture import Hand

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


class HandTracker:
    def __init__(self, model: Path) -> None:
        # Imported here because it takes seconds; --help and the gesture tests
        # should not pay for it.
        import mediapipe as mp

        self._mp = mp
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, frame_bgr: np.ndarray, t: float) -> Hand | None:
        """Find a hand in a BGR camera frame taken at monotonic time `t` (seconds)."""
        mp = self._mp
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # The landmarker rejects timestamps that do not strictly increase.
        self._last_ms = max(self._last_ms + 1, int(t * 1000))
        result = self._landmarker.detect_for_video(image, self._last_ms)
        if not result.hand_landmarks:
            return None
        return Hand(
            image=[(p.x, p.y) for p in result.hand_landmarks[0]],
            world=[(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]],
        )

    def close(self) -> None:
        self._landmarker.close()
