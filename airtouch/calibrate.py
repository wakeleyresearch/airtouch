"""The calibration screen, and where its result is kept.

The screen shows dots on a fullscreen window while the camera measures the
user's eyes, and a gaze model is fitted from that. Only the fitted numbers are
saved. No camera picture is stored or shown.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration import NO_FACE, CalibrationSession
from .camera import frames
from .face import Face, FaceTracker
from .gaze_model import GazeModel
from .gaze_pointer import GazePointer, PointerConfig

_WINDOW = "AirTouch calibration"
_FORMAT = 1  # of the saved file

_ESC, _ENTER, _SPACE = 27, 13, 32
# Seconds the result stays on screen if no key is pressed, so that a forgotten
# window does not keep the camera on.
_LINGER_S = 60.0
# An expected miss above this share of the screen diagonal is too coarse to be useful.
_COARSE = 0.12

_CANVAS_WIDTH = 1440
# Colours, blue-green-red.
_BACKGROUND = (38, 38, 38)
_TEXT = (215, 215, 215)
_DIM = (125, 125, 125)
_ACCENT = (60, 190, 255)
_GOOD = (120, 200, 120)
_ALERT = (90, 90, 255)

_INTRO = (
    "A dot will appear in nine places, for about half a minute in all.",
    "Look at the dot until it moves on.",
    "While you look at it, slowly turn your head a little: left and right, up and down.",
    "Sit the way you normally do, with light on your face.",
)
_TRY = "Look around: the ring goes where the pointer would. Press any key when you have seen enough."


@dataclass(frozen=True)
class Saved:
    """A calibration as it was saved."""

    model: GazeModel
    created: str  # local date and time


def path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "airtouch" / "gaze.json"


def save(model: GazeModel) -> Path:
    target = path()
    target.parent.mkdir(parents=True, exist_ok=True)
    data = {"format": _FORMAT, "created": time.strftime("%Y-%m-%d %H:%M"), "model": model.to_dict()}
    partial = target.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=1) + "\n")
    partial.replace(target)  # so that a half-written file is never read
    return target


def load() -> Saved | None:
    """The saved calibration, or None when there is none yet.

    Raises ValueError, with what to do about it, when the file cannot be used.
    """
    try:
        text = path().read_text()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ValueError(f"cannot read the saved calibration: {error}") from None
    try:
        data = json.loads(text)
        if data["format"] != _FORMAT:
            raise ValueError("it was made by another version")
        return Saved(GazeModel.from_dict(data["model"]), str(data["created"]))
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"the saved calibration at {path()} cannot be used ({error!r}).\n"
            "Make a new one with: uv run airtouch --calibrate"
        ) from None


def expected_miss_cm(model: GazeModel) -> float:
    """How far from the gaze the pointer typically lands, judged at calibration."""
    return model.cv_error * math.hypot(*model.screen_mm) / 10.0


class _Cancelled(Exception):
    """The user pressed Esc or q, or closed the window."""


class _Screen:
    """A fullscreen window to draw on. Positions are screen fractions."""

    def __init__(self, screen_mm: tuple[float, float]) -> None:
        self._width = _CANVAS_WIDTH
        self._height = round(_CANVAS_WIDTH * screen_mm[1] / screen_mm[0])
        self._canvas = np.empty((self._height, self._width, 3), np.uint8)
        # FREERATIO stretches the picture over the whole window, so a point at
        # some fraction of the picture is at that fraction of the screen.
        cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.setWindowProperty(_WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self.clear()

    def clear(self) -> None:
        self._canvas[:] = _BACKGROUND

    def _pixel(self, point: tuple[float, float]) -> tuple[int, int]:
        return int(point[0] * self._width), int(point[1] * self._height)

    def text(self, line: str, v: float, color: tuple[int, int, int] = _TEXT, scale: float = 0.8) -> None:
        """One line, centred, with its middle at height `v`."""
        (width, height), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        origin = ((self._width - width) // 2, int(v * self._height) + height // 2)
        cv2.putText(self._canvas, line, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

    def target(self, point: tuple[float, float], dwell: float) -> None:
        """A dot to look at, with a ring that closes in as it is held."""
        centre = self._pixel(point)
        cv2.circle(self._canvas, centre, round(36 - 24 * dwell), _ACCENT, 3, cv2.LINE_AA)
        cv2.circle(self._canvas, centre, 6, _TEXT, -1, cv2.LINE_AA)
        cv2.circle(self._canvas, centre, 2, _BACKGROUND, -1, cv2.LINE_AA)

    def ring(self, point: tuple[float, float]) -> None:
        cv2.circle(self._canvas, self._pixel(point), 30, _ACCENT, 3, cv2.LINE_AA)

    def spot(self, point: tuple[float, float]) -> None:
        cv2.circle(self._canvas, self._pixel(point), 4, _DIM, -1, cv2.LINE_AA)

    def bar(self, progress: float) -> None:
        """How far through, as a line along the bottom edge."""
        end = (int(progress * self._width), self._height - 1)
        cv2.rectangle(self._canvas, (0, self._height - 6), end, _ACCENT, -1)

    def show(self) -> int:
        """Put the drawing on screen. Returns the key pressed, or -1.

        Raises _Cancelled when the user wants out.
        """
        cv2.imshow(_WINDOW, self._canvas)
        key = cv2.waitKey(1)
        key = key & 0xFF if key >= 0 else -1
        if key in (_ESC, ord("q")) or cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            raise _Cancelled
        return key

    def covers_screen(self) -> bool:
        """Whether the window sits at the screen's top-left corner, as a
        fullscreen window does. If the desktop refused fullscreen, the dots
        are not where the model is told they are."""
        x, y, _width, _height = cv2.getWindowImageRect(_WINDOW)
        return x == 0 and y == 0


def _stream(cap: cv2.VideoCapture) -> Iterator[tuple[np.ndarray, float]]:
    yield from frames(cap)
    raise RuntimeError("the camera stopped delivering frames")


def _framing(face: Face | None) -> tuple[str, tuple[int, int, int]]:
    """A line on how well the camera sees the user, and the colour to show it in."""
    if face is None:
        return "The camera cannot see your face.", _ALERT
    first, second = face.eyes
    x, y = (first.iris[0] + second.iris[0]) / 2, (first.iris[1] + second.iris[1]) / 2
    if not (0.2 <= x <= 0.8 and 0.2 <= y <= 0.8):
        return "Your face is near the edge of the camera's view: move, or tilt the screen.", _ALERT
    return "The camera sees your face.", _GOOD


def _ready(screen: _Screen, stream: Iterator, tracker: FaceTracker) -> None:
    """Explain what is coming, and wait until the user starts it."""
    for frame, t in stream:
        face = tracker.detect(frame, t)
        screen.clear()
        screen.text("AirTouch eye calibration", 0.22, scale=1.3)
        for row, line in enumerate(_INTRO):
            screen.text(line, 0.36 + 0.06 * row)
        status, colour = _framing(face)
        screen.text(status, 0.66, colour)
        screen.text("Press Space to start. Esc cancels.", 0.78, _TEXT if face is not None else _DIM)
        if screen.show() in (_SPACE, _ENTER) and face is not None:
            return


def _dots(
    screen: _Screen, stream: Iterator, tracker: FaceTracker, screen_mm: tuple[float, float]
) -> tuple[GazeModel | None, str]:
    """Show the dots and collect what the camera measures.

    Returns the fitted model, or None if it could not be fitted, and the
    session's closing line either way.
    """
    session = CalibrationSession(screen_mm=screen_mm)
    for frame, t in stream:
        face = tracker.detect(frame, t)
        prompt = session.update(None if face is None else face.sample, t)
        if prompt.finished:
            return session.model, prompt.instruction
        screen.clear()
        screen.target(prompt.target, prompt.dwell)
        screen.bar(prompt.progress)
        # The instruction goes where the dot is not, and stays dim: it must not
        # draw the eyes away from the dot.
        lost = prompt.instruction == NO_FACE
        screen.text(prompt.instruction, 0.3 if prompt.target[1] > 0.6 else 0.75, _ALERT if lost else _DIM, 0.7)
        screen.show()
    raise AssertionError("the frame stream ends by raising")


def _hold(screen: _Screen, stream: Iterator, line: str) -> None:
    """Keep one line on screen until a key is pressed."""
    started = None
    for _frame, t in stream:
        started = t if started is None else started
        screen.clear()
        screen.text(line, 0.46)
        screen.text("Press any key.", 0.56, _DIM, 0.7)
        if screen.show() >= 0 or t - started > _LINGER_S:
            return


def _try_out(screen: _Screen, stream: Iterator, tracker: FaceTracker, model: GazeModel, headline: str) -> None:
    """Let the user see the result: a ring goes where the pointer would."""
    pointer = GazePointer(PointerConfig(noise=model.noise, wander=model.wander, screen_mm=model.screen_mm))
    place = started = None
    for frame, t in stream:
        started = t if started is None else started
        face = tracker.detect(frame, t)
        sample = None if face is None else face.sample
        gaze = model.predict(sample) if sample is not None and sample.valid else None
        for event in pointer.update(gaze, t):
            place = (event.x, event.y)
        screen.clear()
        screen.text(headline, 0.45)
        screen.text(_TRY, 0.53, _DIM, 0.7)
        if gaze is not None:
            screen.spot(gaze)  # the unsteadied estimate, to show what the pointer is spared
        if place is not None:
            screen.ring(place)
        if screen.show() >= 0 or t - started > _LINGER_S:
            return


def _report(model: GazeModel, target: Path) -> str:
    cm = math.hypot(*model.screen_mm) / 10.0
    held_out = ", ".join(f"{name} {error * cm:.1f}" for name, error in model.cv_errors.items())
    lines = [
        f"Calibration saved to {target}.",
        f"Expected miss: about {expected_miss_cm(model):.1f} cm (estimator: {model.estimator}).",
        f"Scatter while the eyes rest: {model.noise * cm:.1f} cm from frame to frame, "
        f"{model.wander * cm:.1f} cm after averaging.",
        f"Held-out miss of each estimator, cm: {held_out}.",
    ]
    if model.cv_error > _COARSE:
        lines.append(
            "That is coarse. More light on your face, and keeping your eyes on each dot "
            "until it moves on, usually help: run the calibration again."
        )
    return "\n".join(lines)


def run(cap: cv2.VideoCapture, tracker: FaceTracker, screen_mm: tuple[float, float]) -> int:
    """Walk the user through a calibration and save the result.

    Returns the process exit code: 0 when a calibration was saved.
    """
    screen = _Screen(screen_mm)
    stream = _stream(cap)
    try:
        try:
            _ready(screen, stream, tracker)
            covered = screen.covers_screen()
            model, verdict = _dots(screen, stream, tracker, screen_mm)
        except _Cancelled:
            print("Calibration cancelled. Nothing was saved.")
            return 1
        if model is None:
            print(f"{verdict}. Nothing was saved.")
            with contextlib.suppress(_Cancelled):
                _hold(screen, stream, verdict)
            return 1
        print(_report(model, save(model)))
        if not covered:
            print(
                "Warning: the calibration window did not cover the whole screen, so the dots "
                "were not where the model was told. Expect the pointer to be off; calibrate again."
            )
        with contextlib.suppress(_Cancelled):
            _try_out(screen, stream, tracker, model, verdict)
        return 0
    finally:
        cv2.destroyWindow(_WINDOW)
