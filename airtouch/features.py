"""Per-frame gaze measurements from MediaPipe face landmarks. Pure logic, no I/O.

A GazeSample says where the irises sit within the eyes and how the head is
posed in one camera frame. Turning samples into a point on the screen is the
job of the calibrated gaze model, not of this module.

Everything here describes the camera's view, not mirrored: the user's right
eye is the one nearer the left edge of the image.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass

Point = tuple[float, float]

# Eyelid opening, in eye widths, below which too little of the iris shows to
# place it. Open eyes measure 0.2 to 0.45.
MIN_OPENNESS = 0.12


@dataclass(frozen=True)
class EyeIndices:
    """Where one eye's points sit in MediaPipe's list of face landmarks."""

    iris: int  # centre of the iris
    left: int  # the corner nearer the left edge of the image
    right: int
    upper: int  # middle of the upper eyelid
    lower: int


# The eye nearer the left edge of the image first. MediaPipe names them from the
# user's side, so its "right eye" is the first one here.
EYES = (
    EyeIndices(iris=468, left=33, right=133, upper=159, lower=145),
    EyeIndices(iris=473, left=362, right=263, upper=386, lower=374),
)


@dataclass(frozen=True)
class GazeSample:
    eye_x: float     # iris offset from the eye centre along the eye's corner-to-corner axis, in eye widths, mean of both eyes; + = toward image right
    eye_y: float     # iris offset perpendicular to that axis, in eye widths; + = toward image bottom
    yaw: float       # head turn; + = face turned toward image right
    pitch: float     # head nod; + = face tilted toward image bottom
    roll: float      # head tilt; + = clockwise in the image
    x: float         # head position in the camera frame, cm; + = image right
    y: float         # cm; + = image bottom
    z: float         # distance from the camera, cm, positive
    openness: float  # eyelid opening / eye width, mean of both eyes
    valid: bool      # False during blinks or when the eyes are not reliably measurable


def measure_eye(
    landmarks: Sequence[Sequence[float]], eye: EyeIndices, frame_size: tuple[int, int]
) -> tuple[float, float, float]:
    """One eye's iris offset along and across the corner-to-corner axis, and
    its eyelid opening, all in eye widths.

    Works in pixels, because landmark fractions are stretched differently
    along the frame's width and height.
    """
    width, height = frame_size

    def pixel(index: int) -> Point:
        return landmarks[index][0] * width, landmarks[index][1] * height

    (lx, ly), (rx, ry) = pixel(eye.left), pixel(eye.right)
    span = math.hypot(rx - lx, ry - ly)
    if span == 0.0:
        return 0.0, 0.0, 0.0
    ax, ay = (rx - lx) / span, (ry - ly) / span  # along the eye, toward image right
    dx, dy = -ay, ax  # across the eye, toward image bottom
    ix, iy = pixel(eye.iris)
    ox, oy = ix - (lx + rx) / 2, iy - (ly + ry) / 2
    (ux, uy), (bx, by) = pixel(eye.upper), pixel(eye.lower)
    return (
        (ox * ax + oy * ay) / span,
        (ox * dx + oy * dy) / span,
        ((bx - ux) * dx + (by - uy) * dy) / span,
    )


def head_pose(matrix: Sequence[Sequence[float]]) -> tuple[float, float, float, float, float, float]:
    """Yaw, pitch, roll (radians) and x, y, z (cm) from a facial transformation matrix.

    MediaPipe's matrix places its model face in camera space with x toward
    image right, y toward image top and z toward the camera, in centimetres.
    The model face looks along +z, so the third column is where the nose points.
    """
    yaw = math.atan2(matrix[0][2], matrix[2][2])
    pitch = math.asin(min(max(-matrix[1][2], -1.0), 1.0))
    roll = math.atan2(-matrix[1][0], matrix[1][1])
    return yaw, pitch, roll, float(matrix[0][3]), float(-matrix[1][3]), float(-matrix[2][3])


def gaze_sample(
    landmarks: Sequence[Sequence[float]],
    matrix: Sequence[Sequence[float]],
    frame_size: tuple[int, int],
) -> GazeSample:
    """Build a GazeSample from one face found by MediaPipe's face landmarker.

    `landmarks` are the face's 478 points as (x, y) fractions of the frame,
    `matrix` is its 4x4 facial transformation matrix, and `frame_size` is the
    frame's (width, height) in pixels.
    """
    (ax, ay, a_open), (bx, by, b_open) = (measure_eye(landmarks, eye, frame_size) for eye in EYES)
    yaw, pitch, roll, x, y, z = head_pose(matrix)
    return GazeSample(
        eye_x=(ax + bx) / 2,
        eye_y=(ay + by) / 2,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        x=x,
        y=y,
        z=z,
        openness=(a_open + b_open) / 2,
        # One closed eye is enough to spoil the mean of the two.
        valid=min(a_open, b_open) >= MIN_OPENNESS,
    )


@dataclass(frozen=True)
class EyePoints:
    """One eye's landmarks as (x, y) fractions of the camera frame, for drawing."""

    iris: Point
    left: Point
    right: Point
    upper: Point
    lower: Point


def eye_points(landmarks: Sequence[Sequence[float]]) -> tuple[EyePoints, EyePoints]:
    """The points of both eyes, the eye nearer the left edge of the image first."""

    def point(index: int) -> Point:
        return float(landmarks[index][0]), float(landmarks[index][1])

    first, second = (
        EyePoints(
            iris=point(eye.iris),
            left=point(eye.left),
            right=point(eye.right),
            upper=point(eye.upper),
            lower=point(eye.lower),
        )
        for eye in EYES
    )
    return first, second


class BlinkGate:
    """Marks samples invalid during a blink and for a moment after it.

    A blink shows as the eyelid opening falling well below its recent level.
    Judging against the recent level rather than a fixed one keeps samples
    valid when the eyes narrow slowly and stay narrow, as they do when the
    user looks down toward the bottom of the screen.

    While an eyelid is still moving it hides part of the iris and drags the
    iris estimate along with it, so samples stay invalid for `hold_s` after
    the eyes reopen.
    """

    def __init__(self, drop: float = 0.6, memory_s: float = 1.0, hold_s: float = 0.1) -> None:
        """A blink is an opening below `drop` times the level of roughly the
        last `memory_s` seconds."""
        self._drop = drop
        self._memory_s = memory_s
        self._hold_s = hold_s
        self._level: float | None = None
        self._t = 0.0
        self._until = -math.inf

    def __call__(self, sample: GazeSample, t: float) -> GazeSample:
        if self._level is None:
            self._level, self._t = sample.openness, t
        blinking = not sample.valid or sample.openness < self._drop * self._level
        # The level follows the opening slowly: a blink barely moves it, but
        # an opening that stays changed becomes the new normal.
        weight = 1.0 - math.exp(-max(t - self._t, 0.0) / self._memory_s)
        self._level += weight * (sample.openness - self._level)
        self._t = t
        if blinking:
            self._until = t + self._hold_s
        if sample.valid and t < self._until:
            return dataclasses.replace(sample, valid=False)
        return sample
