"""Turns noisy gaze points into calm pointer moves. Pure logic, no I/O.

The eyes jump from one resting place to the next, and the estimate of where
they rest is off by centimetres from frame to frame. So the pointer does not
follow the gaze continuously. It jumps when the gaze has clearly landed
somewhere new, sharpens its position for a moment as samples accumulate, then
stays put and sends nothing until the gaze clearly lands elsewhere. While it is
silent the user can nudge the pointer with the touchpad without it being
pulled back.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median

from .gesture import Event, Kind

# Numbers of recent samples whose median is compared with the resting place.
# Short ones catch a big jump within two frames; long ones a small jump, later.
_WINDOWS = (3, 5, 9, 15)
# A median of independent samples is this much noisier than their mean.
_MEDIAN_VARIANCE = math.pi / 2
# Frames after which the slow wander of the gaze estimate has renewed itself.
_RENEWAL_FRAMES = 15
# A sample has arrived at a new resting place when it is within this share of
# the jump from it.
_ARRIVED = 0.4


@dataclass(frozen=True)
class PointerConfig:
    """Distances are fractions of the screen diagonal."""

    # Scatter of the gaze point from frame to frame while the eyes rest, and the
    # part of it that averaging over a third of a second does not remove.
    # GazeModel measures both at calibration.
    noise: float = 0.03
    wander: float = 0.015
    # The gaze must land at least this far from where it rested to move the
    # pointer. Keep it above the error of the gaze estimate, so that looking at
    # the pointer itself while nudging it is not taken for a new landing.
    min_jump: float = 0.10
    # How many times the expected scatter a landing must also exceed.
    confidence: float = 3.0
    # Seconds after a landing during which the pointer still sharpens its position.
    refine_s: float = 0.7
    # Sharpening steps smaller than this are not sent.
    deadzone: float = 0.004
    # Gaze further than this outside the screen is looking away: the pointer stays.
    margin: float = 0.15
    # Samples older than this no longer say where the eyes are now.
    memory_s: float = 0.6
    # Samples dropped after a blink or dropout: the first frames of a reopening
    # eye are measured badly.
    guard_frames: int = 2
    # Seconds the pointer stays silent after the user moved it by hand.
    hands_quiet_s: float = 1.0
    screen_mm: tuple[float, float] = (302.0, 189.0)


class GazePointer:
    """Feed it one gaze point per camera frame; it returns pointer moves."""

    def __init__(self, config: PointerConfig = PointerConfig()) -> None:
        self.config = config
        diagonal = math.hypot(*config.screen_mm)
        self._scale = (config.screen_mm[0] / diagonal, config.screen_mm[1] / diagonal)
        self.reset()

    def reset(self) -> None:
        """Forget everything, as when tracking starts."""
        self._recent: deque[tuple[float, float, float]] = deque(maxlen=_WINDOWS[-1])
        self._rest: tuple[float, float] | None = None  # where the eyes are resting
        self._count = 0  # samples behind that estimate
        self._landed = 0.0  # when they arrived there
        self._refining = False
        self._shown: tuple[float, float] | None = None  # last position sent
        self._guard = 0
        self._quiet_until: float | None = None

    def hands_on(self, t: float) -> None:
        """The user moved the pointer by other means (touchpad, mouse) at time
        `t`. The pointer goes silent, and afterwards treats wherever the eyes
        then rest as nothing new: following the pointer with the eyes while
        steering it by hand must not pull it back."""
        self._refining = False
        self._shown = None
        self._quiet_until = t + self.config.hands_quiet_s

    def update(self, point: tuple[float, float] | None, t: float) -> list[Event]:
        """`point` is the gaze estimate for the frame taken at time `t`, as
        screen fractions, or None when there is none (blink, face lost)."""
        cfg = self.config
        if point is None or not (math.isfinite(point[0]) and math.isfinite(point[1])):
            self._guard = cfg.guard_frames
            return []
        if self._guard:
            self._guard -= 1
            return []
        while self._recent and t - self._recent[0][0] > cfg.memory_s:
            self._recent.popleft()
        self._recent.append((t, point[0], point[1]))

        if self._quiet_until is not None:
            if t < self._quiet_until or len(self._recent) < _WINDOWS[0]:
                return []
            # The hand has let go. Wherever the eyes rest now is not news.
            self._quiet_until = None
            self._rest = None
            self._settle_on(self._middle(len(self._recent)), t)
            self._refining = False
            return []
        if self._rest is None:
            if len(self._recent) < _WINDOWS[0]:
                return []
            self._settle_on(self._middle(len(self._recent)), t)
            return self._show()

        landing = self._landing()
        if landing is not None:
            self._settle_on(landing, t)
            return self._show()

        # Still resting in the same place: average the new sample in. Its pull
        # is capped so that a stray sample cannot drag the estimate far.
        du, dv = point[0] - self._rest[0], point[1] - self._rest[1]
        reach = self._length(du, dv)
        pull = min(1.0, 2.5 * cfg.noise / reach) if reach > 0.0 else 0.0
        self._count += 1
        self._rest = (
            self._rest[0] + pull * du / self._count,
            self._rest[1] + pull * dv / self._count,
        )
        if not self._refining:
            return []
        if t - self._landed > cfg.refine_s:
            self._refining = False
            return []
        return self._show(least=cfg.deadzone)

    def _length(self, du: float, dv: float) -> float:
        return math.hypot(du * self._scale[0], dv * self._scale[1])

    def _distance(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        return self._length(a[0] - b[0], a[1] - b[1])

    def _middle(self, count: int) -> tuple[float, float]:
        """Median of the newest `count` samples."""
        newest = list(self._recent)[-count:]
        return median(s[1] for s in newest), median(s[2] for s in newest)

    def _landing(self) -> tuple[float, float] | None:
        """Where the gaze has newly come to rest, if it clearly has."""
        cfg = self.config
        steady = cfg.wander**2
        flicker = max(cfg.noise**2 - steady, 0.0)
        rest = steady / max(1.0, self._count / _RENEWAL_FRAMES) + flicker / self._count
        newest = self._recent[-1][1:]
        for count in _WINDOWS:
            if count > len(self._recent):
                break
            spread = math.sqrt(rest + steady + flicker * _MEDIAN_VARIANCE / count)
            middle = self._middle(count)
            jump = self._distance(middle, self._rest)
            if jump > max(cfg.min_jump, cfg.confidence * spread):
                # A frame caught while the eyes were still in flight lies part
                # of the way: wait until the newest sample agrees.
                return middle if self._distance(newest, middle) < _ARRIVED * jump else None
        return None

    def _settle_on(self, place: tuple[float, float], t: float) -> None:
        """Start resting at `place`, on the recent samples that belong to it."""
        if self._rest is not None:
            reach = _ARRIVED * self._distance(place, self._rest)
            near = [s for s in self._recent if self._distance(s[1:], place) < reach]
            self._recent = deque(near, maxlen=_WINDOWS[-1])
        if self._recent:
            count = len(self._recent)
            place = (sum(s[1] for s in self._recent) / count, sum(s[2] for s in self._recent) / count)
        self._rest = place
        self._count = max(len(self._recent), 1)
        self._landed = t
        self._refining = True

    def _show(self, least: float = 0.0) -> list[Event]:
        """Send the resting place, unless the eyes are off the screen or the
        pointer is already within `least` of it."""
        u, v = self._rest
        margin = self.config.margin
        if not (-margin <= u <= 1.0 + margin and -margin <= v <= 1.0 + margin):
            return []
        place = (min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0))
        if self._shown is not None and self._distance(place, self._shown) <= least:
            return []
        self._shown = place
        return [Event(Kind.HOVER, *place)]
