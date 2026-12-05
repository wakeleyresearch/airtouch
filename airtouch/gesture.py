"""Turns tracked hand positions into touch events. Pure logic, no I/O.

The pointer follows the spot midway between the thumb tip and the index tip.
Pinching the two together is a touch; opening them lifts it.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

# MediaPipe hand landmark indices.
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9

_HISTORY_S = 0.5


@dataclass(frozen=True)
class Hand:
    """One tracked hand: 21 landmarks.

    `image` holds (x, y) as fractions of the camera frame, as the camera sees it
    (not mirrored). `world` holds (x, y, z) in metres relative to the hand.
    """

    image: Sequence[tuple[float, float]]
    world: Sequence[tuple[float, float, float]]


@dataclass(frozen=True)
class Config:
    # Region of the mirrored camera view that maps to the whole screen: x0, y0, x1, y1.
    box: tuple[float, float, float, float] = (0.25, 0.15, 0.75, 0.65)
    # Thumb-to-index distance as a fraction of palm length. Closing below
    # `pinch_down` touches; opening above `pinch_up` lifts.
    pinch_down: float = 0.25
    pinch_up: float = 0.40
    # Frames a pinch change must persist before it counts.
    debounce_frames: int = 2
    # Frames without a hand before an active touch is lifted.
    lost_frames: int = 5
    # Screen fraction the hand must travel while pinched before a tap becomes a drag.
    drag_threshold: float = 0.015
    # Screen fraction the hand must travel before the hover pointer follows.
    hover_deadzone: float = 0.0015
    # A touch lands where the pointer was this long before the pinch registered,
    # because closing the fingers drags the pointer off target.
    rewind_s: float = 0.10
    # One Euro filter: lower min_cutoff is steadier, higher beta is snappier.
    min_cutoff: float = 1.2
    beta: float = 6.0


class Kind(Enum):
    HOVER = "hover"
    DOWN = "down"
    MOVE = "move"
    UP = "up"


@dataclass(frozen=True)
class Event:
    kind: Kind
    x: float = 0.0
    y: float = 0.0


def pinch_ratio(hand: Hand) -> float:
    """Thumb-tip to index-tip distance, relative to palm length."""
    palm = math.dist(hand.world[WRIST], hand.world[MIDDLE_MCP])
    return math.dist(hand.world[THUMB_TIP], hand.world[INDEX_TIP]) / max(palm, 1e-6)


def pointer_point(hand: Hand) -> tuple[float, float]:
    (tx, ty), (ix, iy) = hand.image[THUMB_TIP], hand.image[INDEX_TIP]
    return (tx + ix) / 2, (ty + iy) / 2


def map_to_screen(
    x: float, y: float, box: tuple[float, float, float, float]
) -> tuple[float, float]:
    """Camera-frame point to screen fraction. Mirrors x, so moving the hand
    right moves the pointer right."""
    x0, y0, x1, y1 = box
    u = ((1.0 - x) - x0) / (x1 - x0)
    v = (y - y0) / (y1 - y0)
    return _clamp(u), _clamp(v)


def _clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)


class OneEuro:
    """One Euro filter: heavy smoothing when still, light smoothing when moving."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._t: float | None = None
        self._x = 0.0
        self._dx = 0.0

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._t is None:
            self._t, self._x = t, x
            return x
        dt = max(t - self._t, 1e-3)
        a_d = self._alpha(dt, self._d_cutoff)
        self._dx = a_d * ((x - self._x) / dt) + (1.0 - a_d) * self._dx
        a = self._alpha(dt, self._min_cutoff + self._beta * abs(self._dx))
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x


class TouchEngine:
    """Feed it one tracking result per camera frame; it returns touch events."""

    def __init__(self, config: Config = Config()) -> None:
        self.config = config
        self.ratio = 0.0  # latest pinch ratio, for display
        self._reset_tracking()

    @property
    def touching(self) -> bool:
        return self._down is not None

    def _reset_tracking(self) -> None:
        cfg = self.config
        self._fx = OneEuro(cfg.min_cutoff, cfg.beta)
        self._fy = OneEuro(cfg.min_cutoff, cfg.beta)
        self._history: deque[tuple[float, float, float]] = deque()
        self._missing = 0
        self._pinched = False
        self._streak = 0
        self._down: tuple[float, float] | None = None
        self._anchor = (0.0, 0.0)
        self._dragging = False
        self._last_hover: tuple[float, float] | None = None

    def update(self, hand: Hand | None, t: float) -> list[Event]:
        cfg = self.config
        if hand is None:
            self._missing += 1
            if self._missing < cfg.lost_frames:
                return []
            was_touching = self.touching
            self._reset_tracking()
            return [Event(Kind.UP)] if was_touching else []
        self._missing = 0

        u, v = map_to_screen(*pointer_point(hand), cfg.box)
        u, v = self._fx(u, t), self._fy(v, t)
        self._history.append((t, u, v))
        while self._history[0][0] < t - _HISTORY_S:
            self._history.popleft()
        self.ratio = pinch_ratio(hand)
        closing = self._update_pinch(self.ratio)

        if self._down is None:
            if self._pinched:
                self._down = self._position_at(t - cfg.rewind_s)
                self._anchor = (u, v)
                self._dragging = False
                return [Event(Kind.DOWN, *self._down)]
            if closing:
                return []  # hold the pointer still while a pinch is forming
            if self._last_hover and math.dist(self._last_hover, (u, v)) < cfg.hover_deadzone:
                return []
            self._last_hover = (u, v)
            return [Event(Kind.HOVER, u, v)]

        if not self._pinched:
            self._down = None
            self._last_hover = None
            return [Event(Kind.UP)]
        du, dv = u - self._anchor[0], v - self._anchor[1]
        if not self._dragging:
            if math.hypot(du, dv) < cfg.drag_threshold:
                return []  # still a tap: keep the contact where it landed
            self._dragging = True
        return [Event(Kind.MOVE, _clamp(self._down[0] + du), _clamp(self._down[1] + dv))]

    def _update_pinch(self, ratio: float) -> bool:
        """Debounce the pinch state. Returns True while a pinch is forming but
        not yet confirmed."""
        cfg = self.config
        want = ratio <= cfg.pinch_up if self._pinched else ratio < cfg.pinch_down
        if want == self._pinched:
            self._streak = 0
            return False
        self._streak += 1
        if self._streak >= cfg.debounce_frames:
            self._pinched = want
            self._streak = 0
            return False
        return want

    def _position_at(self, when: float) -> tuple[float, float]:
        """Filtered pointer position at time `when`, or the oldest one known."""
        _, u, v = self._history[0]
        for t, hu, hv in self._history:
            if t > when:
                break
            u, v = hu, hv
        return u, v
