"""The gaze calibration procedure. Pure logic: no window, no camera.

The caller owns the screen and the camera. Once per camera frame it passes the
current GazeSample (or None when no face is found) and the time to
`CalibrationSession.update`, and draws what the returned `Prompt` says: a dot
to look at, a progress figure and one line of instruction. When the prompt
says it is finished, the session holds the fitted model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .features import GazeSample
from .gaze_model import GazeModel, fit_gaze_model

# A 3x3 grid, kept in from the edges. The order starts at the centre and then
# crosses the screen each time, so that the glance onto every dot is a large
# and obvious one, easy to tell from the fixation that follows.
_LOW, _MID, _HIGH = 0.08, 0.5, 0.92
DEFAULT_TARGETS: tuple[tuple[float, float], ...] = (
    (_MID, _MID),
    (_LOW, _LOW),
    (_HIGH, _HIGH),
    (_LOW, _HIGH),
    (_HIGH, _LOW),
    (_MID, _HIGH),
    (_MID, _LOW),
    (_HIGH, _MID),
    (_LOW, _MID),
)

# A face gone for longer than this has moved: the current dot starts over.
_LOST_S = 0.5
# Longest step between frames that still counts as time spent looking.
_MAX_FRAME_S = 0.1

_LOOK = "Look at the dot and keep looking at it while you slowly turn your head a little"
NO_FACE = "The camera cannot see your face"


@dataclass(frozen=True)
class Prompt:
    """What to show the user right now."""

    target: tuple[float, float] | None  # where to draw the dot, as screen fractions
    dwell: float  # 0..1 through the current dot, for animating it
    progress: float  # 0..1 through the whole procedure
    instruction: str
    finished: bool


class CalibrationSession:
    """Walks the user through the calibration dots and fits a GazeModel.

    Each dot is shown for `settle_s` seconds that are not used (the eyes need
    time to get there), then until `collect_s` seconds of usable samples have
    been gathered; blinks only stretch that. The user is asked to move the
    head a little while looking, because a model fitted on a still head is
    less accurate once the user sits differently.

    Afterwards `model` is the fitted GazeModel, whose `cv_error` is the
    expected miss as a fraction of the screen diagonal, or None with the
    reason in `failure`.
    """

    def __init__(
        self,
        targets: Sequence[tuple[float, float]] = DEFAULT_TARGETS,
        screen_mm: tuple[float, float] = (302.0, 189.0),
        settle_s: float = 0.7,
        collect_s: float = 2.3,
    ) -> None:
        self._targets = tuple(targets)
        self._screen_mm = screen_mm
        self._settle_s = settle_s
        self._collect_s = collect_s
        self.model: GazeModel | None = None
        self.failure: str | None = None  # why there is no model
        self.cancelled = False
        self.finished = False
        self._index = 0
        self._shown_at: float | None = None  # when the face first saw the current dot
        self._collected = 0.0  # seconds of usable samples on the current dot
        self._last_t: float | None = None
        self._last_seen: float | None = None
        self._current: list[GazeSample] = []
        self._samples: list[GazeSample] = []
        self._groups: list[int] = []

    def cancel(self) -> None:
        """The user gave up. Nothing is fitted."""
        if not self.finished:
            self.finished = True
            self.cancelled = True
            self.failure = "cancelled"

    def update(self, sample: GazeSample | None, t: float) -> Prompt:
        """Take the frame captured at time `t` (seconds, monotonic) and say
        what to show next."""
        if self.finished:
            return self._prompt()
        step = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), _MAX_FRAME_S)
        self._last_t = t

        if sample is None:
            if self._last_seen is not None and t - self._last_seen <= _LOST_S:
                return self._prompt()  # a dropped frame or two
            self._restart_target()
            return self._prompt(NO_FACE)
        self._last_seen = t
        if self._shown_at is None:
            self._shown_at = t
        if t - self._shown_at >= self._settle_s and sample.valid:
            self._current.append(sample)
            self._collected += step
            if self._collected >= self._collect_s:
                self._next_target()
        return self._prompt()

    def _restart_target(self) -> None:
        self._shown_at = None
        self._collected = 0.0
        self._current = []

    def _next_target(self) -> None:
        self._samples += self._current
        self._groups += [self._index] * len(self._current)
        self._index += 1
        self._restart_target()
        if self._index < len(self._targets):
            return
        self.finished = True
        try:
            self.model = fit_gaze_model(
                self._samples,
                [self._targets[group] for group in self._groups],
                self._groups,
                self._screen_mm,
            )
        except ValueError as error:
            self.failure = str(error)

    def _prompt(self, instruction: str = _LOOK) -> Prompt:
        if not self.finished:
            dwell = min(self._collected / self._collect_s, 1.0)
            return Prompt(
                target=self._targets[self._index],
                dwell=dwell,
                progress=(self._index + dwell) / len(self._targets),
                instruction=instruction,
                finished=False,
            )
        if self.cancelled:
            return Prompt(None, 0.0, 0.0, "Calibration cancelled", True)
        if self.model is None:
            return Prompt(None, 0.0, 0.0, f"Calibration failed: {self.failure}", True)
        miss_cm = self.model.cv_error * math.hypot(*self._screen_mm) / 10.0
        done = f"Calibrated: the pointer typically lands about {miss_cm:.1f} cm from where you look"
        return Prompt(None, 1.0, 1.0, done, True)
