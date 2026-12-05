"""Runs the two inputs on each camera frame and decides who moves the pointer.

Pure logic: the trackers are passed in, so tests can use scripted ones.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from .gaze_model import GazeModel
from .gaze_pointer import GazePointer, PointerConfig
from .gesture import Event, Hand, TouchEngine

if TYPE_CHECKING:
    from .face import Face

# While the eye tracker is running and no hand is in view, the hand tracker
# looks for one on every third frame only. Looking is its slow path, and the
# frame rate belongs to the eyes.
_SEARCH_EVERY = 3

# Seconds the eyes stay silent after the hand has left the view. Wherever they
# rest when that time is up is where the pointer already is, as far as they are
# concerned: only the next place they come to rest moves it.
_HAND_QUIET_S = 0.5

# The eyes keep the pointer this far inside the screen, as a screen fraction.
# A gaze estimate beyond the screen lands exactly on its edge, and a pointer
# thrown into the top-left corner opens GNOME's Activities overview.
_EDGE = 0.005


class HandFinder(Protocol):
    def detect(self, frame: object, t: float) -> Hand | None: ...


class FaceFinder(Protocol):
    def detect(self, frame: object, t: float) -> Face | None: ...


class HandSchedule:
    """Decides on which frames the hand tracker runs.

    Following a hand that is in view is cheap, but looking for one is not. So
    while no hand is in view the tracker runs only on every `search_every`-th
    frame.

    `lost_frames` must match the touch engine's: a hand that vanishes is still
    looked for on every frame until the engine has given up on it, so that the
    engine sees every miss and lifts any touch in progress.
    """

    def __init__(self, search_every: int, lost_frames: int) -> None:
        self._search_every = search_every
        self._lost_frames = lost_frames
        self._searching = True
        self._skipped = search_every  # so the very first frame is checked
        self._misses = 0

    def due(self) -> bool:
        """Whether the hand tracker should run on the next frame."""
        if not self._searching:
            return True
        self._skipped += 1
        if self._skipped < self._search_every:
            return False
        self._skipped = 0
        return True

    def record(self, found: bool) -> None:
        """Report whether the tracker found a hand on a frame it ran on."""
        if found:
            self._searching = False
            self._misses = 0
        elif not self._searching:
            self._misses += 1
            if self._misses >= self._lost_frames:
                self._searching = True
                self._skipped = 0


def _inside(event: Event) -> Event:
    return Event(
        event.kind,
        min(max(event.x, _EDGE), 1.0 - _EDGE),
        min(max(event.y, _EDGE), 1.0 - _EDGE),
    )


class Pipeline:
    """One camera frame in, pointer and touch events out.

    Give it a hand tracker with a touch engine, a face tracker with a
    calibrated gaze model, or both. With both, the hand outranks the eyes:
    while a hand is in view it alone moves the pointer, and afterwards the
    eyes take the pointer back only when they come to rest somewhere new. The
    two never pull it back and forth.

    `hand`, `face`, `gaze` and `eye_pointer` describe the latest frame, for a
    preview to draw; `engine` and `model` are None for an input that is off.
    """

    def __init__(
        self,
        hands: HandFinder | None = None,
        engine: TouchEngine | None = None,
        faces: FaceFinder | None = None,
        model: GazeModel | None = None,
    ) -> None:
        if (hands is None) != (engine is None) or (faces is None) != (model is None):
            raise ValueError("a tracker and what interprets it go together")
        self._hands = hands
        self.engine = engine
        self._faces = faces
        self.model = model
        self._schedule: HandSchedule | None = None
        self._pointer: GazePointer | None = None
        if engine is not None:
            every = 1 if faces is None else _SEARCH_EVERY
            self._schedule = HandSchedule(every, engine.config.lost_frames)
        if model is not None:
            self._pointer = GazePointer(
                PointerConfig(
                    noise=model.noise,
                    wander=model.wander,
                    screen_mm=model.screen_mm,
                    hands_quiet_s=_HAND_QUIET_S,
                )
            )
        self.hand: Hand | None = None
        self.face: Face | None = None
        self.gaze: tuple[float, float] | None = None  # where the eyes look; may be off the screen
        self.eye_pointer: tuple[float, float] | None = None  # where the eyes last put the pointer

    def process(self, frame: object, t: float) -> list[Event]:
        """Handle the frame taken at monotonic time `t` (seconds)."""
        events: list[Event] = []
        if self._hands is not None and self._schedule.due():
            self.hand = self._hands.detect(frame, t)
            self._schedule.record(self.hand is not None)
            events += self.engine.update(self.hand, t)
        if self._faces is not None:
            self.face = self._faces.detect(frame, t)
            sample = None if self.face is None else self.face.sample
            self.gaze = self.model.predict(sample) if sample is not None and sample.valid else None
            if self.engine is not None and (self.hand is not None or self.engine.touching):
                self._pointer.hands_on(t)
            moves = [_inside(event) for event in self._pointer.update(self.gaze, t)]
            if moves:
                self.eye_pointer = (moves[-1].x, moves[-1].y)
            events += moves
        return events
