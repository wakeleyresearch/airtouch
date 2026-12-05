"""The run loop: camera -> trackers -> events -> the desktop. Also the self-check."""

from __future__ import annotations

import argparse
import contextlib
import glob
import math
import os
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import calibrate, mutter, uinput
from .camera import frames, open_camera
from .control import Pipeline
from .face import MODEL_URL as FACE_MODEL_URL
from .face import Face, FaceTracker
from .gesture import INDEX_TIP, THUMB_TIP, Config, Event, Hand, Kind, TouchEngine
from .tracker import MODEL_URL as HAND_MODEL_URL
from .tracker import HandTracker

_WINDOW = "AirTouch preview (q to quit)"
_FALLBACK_SCREEN_MM = (302, 189)
# Seconds --check watches the camera, to count what it really delivers.
_CHECK_S = 1.0

_CALIBRATE_HELP = "The eyes are not calibrated yet. Do that first:\n\n    uv run airtouch --calibrate"

_UINPUT_HELP = f"""\
No permission to create virtual input devices ({uinput.UINPUT_PATH}).
Run these once, from the project folder:

    sudo install -m 0644 udev/70-airtouch-uinput.rules /etc/udev/rules.d/
    sudo udevadm control --reload
    sudo udevadm trigger /sys/devices/virtual/misc/uinput

Or use --dry-run to track without injecting anything."""

_MUTTER_NOTE = (
    "GNOME shows its orange screen-sharing mark in the top bar while AirTouch runs: that is\n"
    "how AirTouch is allowed to move the pointer. Nothing on the screen is recorded, and\n"
    "clicking the mark stops AirTouch."
)


def _model_help(what: str, model: Path, url: str) -> str:
    return f"{what} model not found at {model}.\nDownload it with:\n\n    curl -L -o {model} {url}"


def screen_size_mm() -> tuple[int, int]:
    """Physical size of the built-in panel, from its EDID."""
    for path in glob.glob("/sys/class/drm/card*-eDP-*/edid"):
        try:
            edid = Path(path).read_bytes()
        except OSError:
            continue
        if len(edid) >= 72:
            timing = edid[54:72]  # first detailed timing descriptor
            width = timing[12] | ((timing[14] & 0xF0) << 4)
            height = timing[13] | ((timing[14] & 0x0F) << 8)
            if width and height:
                return width, height
    return _FALLBACK_SCREEN_MM


class DeviceSink:
    """Sends events to the desktop through virtual input devices."""

    closed = False  # the devices stay until close()

    def __init__(self) -> None:
        self._touch = uinput.VirtualTouchscreen(screen_size_mm())
        try:
            self._pointer = uinput.VirtualPointer()
        except BaseException:
            self._touch.close()
            raise

    def handle(self, event: Event) -> None:
        if event.kind is Kind.HOVER:
            self._pointer.move(event.x, event.y)
        elif event.kind is Kind.DOWN:
            self._touch.down(event.x, event.y)
        elif event.kind is Kind.MOVE:
            self._touch.move(event.x, event.y)
        else:
            self._touch.up()

    def close(self) -> None:
        self._touch.up()
        self._touch.close()
        self._pointer.close()


class PrintSink:
    """Dry run: says what would be done instead of doing it."""

    closed = False
    _STEP = 0.05  # pointer moves shorter than this, as a screen fraction, get no line

    def __init__(self) -> None:
        self._reported: tuple[float, float] | None = None

    def handle(self, event: Event) -> None:
        if event.kind is Kind.HOVER:
            last = self._reported
            if last is None or math.hypot(event.x - last[0], event.y - last[1]) >= self._STEP:
                self._reported = (event.x, event.y)
                print(f"pointer to {event.x:.2f}, {event.y:.2f}", flush=True)
        elif event.kind is Kind.DOWN:
            print(f"touch down at {event.x:.3f}, {event.y:.3f}", flush=True)
        elif event.kind is Kind.UP:
            print("touch up", flush=True)

    def close(self) -> None:
        pass


def _backend(wanted: str) -> str:
    """Which way input reaches the desktop: "mutter" or "uinput".

    GNOME's own interface comes first, because it needs no setup. Raises
    RuntimeError, saying what to do, when the wanted way is not open.
    """
    if wanted != "uinput" and mutter.available():
        return "mutter"
    if wanted == "mutter":
        raise RuntimeError("This desktop does not offer GNOME's input interface. Try --backend uinput.")
    if os.access(uinput.UINPUT_PATH, os.W_OK):
        return "uinput"
    raise RuntimeError(_UINPUT_HELP)


def _draw_hand(view: np.ndarray, hand: Hand | None, engine: TouchEngine) -> str:
    """Mark the hand on the mirrored camera view. Returns a line describing it."""
    height, width = view.shape[:2]
    x0, y0, x1, y1 = engine.config.box
    cv2.rectangle(
        view,
        (int(x0 * width), int(y0 * height)),
        (int(x1 * width), int(y1 * height)),
        (255, 200, 0),
        2,
    )
    if hand is None:
        return "no hand"
    points = [(int((1.0 - x) * width), int(y * height)) for x, y in hand.image]
    for point in points:
        cv2.circle(view, point, 4, (220, 220, 220), -1)
    color = (0, 0, 255) if engine.touching else (0, 255, 0)
    cv2.line(view, points[THUMB_TIP], points[INDEX_TIP], color, 4)
    return f"{'TOUCH' if engine.touching else 'hover'}  pinch {engine.ratio:.2f}"


def _draw_eyes(view: np.ndarray, pipeline: Pipeline) -> str:
    """Mark the eyes on the mirrored camera view, and draw a small picture of
    the screen with where they look (ring) and where they last put the pointer
    (dot). Returns a line describing it."""
    height, width = view.shape[:2]
    screen_mm = pipeline.model.screen_mm
    map_width = 256
    map_height = round(map_width * screen_mm[1] / screen_mm[0])
    left, top = width - map_width - 20, height - map_height - 20

    def on_map(point: tuple[float, float]) -> tuple[int, int]:
        u, v = (min(max(value, 0.0), 1.0) for value in point)
        return int(left + u * map_width), int(top + v * map_height)

    cv2.rectangle(view, (left, top), (left + map_width, top + map_height), (255, 200, 0), 2)
    if pipeline.eye_pointer is not None:
        cv2.circle(view, on_map(pipeline.eye_pointer), 6, (255, 255, 255), -1)
    if pipeline.gaze is not None:
        cv2.circle(view, on_map(pipeline.gaze), 11, (0, 255, 0), 2)

    face = pipeline.face
    if face is None:
        return "eyes: no face"
    color = (0, 255, 0) if face.sample.valid else (0, 0, 255)
    for eye in face.eyes:
        left_corner, right_corner, iris = (
            (int((1.0 - x) * width), int(y * height)) for x, y in (eye.left, eye.right, eye.iris)
        )
        cv2.line(view, left_corner, right_corner, (220, 220, 220), 1)
        cv2.circle(view, iris, 4, color, -1)
    if pipeline.gaze is None:
        return "eyes: blink"
    return f"eyes: looking at {pipeline.gaze[0]:.2f}, {pipeline.gaze[1]:.2f}"


def _show_preview(frame: np.ndarray, pipeline: Pipeline) -> bool:
    """Draw what is being tracked. Returns False when the user asks to quit."""
    view = cv2.flip(frame, 1)
    lines = []
    if pipeline.engine is not None:
        lines.append(_draw_hand(view, pipeline.hand, pipeline.engine))
    if pipeline.model is not None:
        lines.append(_draw_eyes(view, pipeline))
    for row, line in enumerate(lines):
        cv2.putText(view, line, (20, 50 + 45 * row), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    height, width = view.shape[:2]
    cv2.imshow(_WINDOW, cv2.resize(view, (960, round(960 * height / width))))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        return False
    return cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) >= 1


def _interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def _fail(message: object) -> int:
    print(message, file=sys.stderr)
    return 1


def run(args: argparse.Namespace, config: Config) -> int:
    try:
        saved = None if args.mode == "touch" else calibrate.load()
    except ValueError as error:
        return _fail(error)
    mode = args.mode
    if mode == "auto":
        mode = "touch" if saved is None else "both"
    elif mode != "touch" and saved is None:
        return _fail(_CALIBRATE_HELP)
    use_hand, use_eyes = mode != "eyes", mode != "touch"
    if use_hand and not args.model.exists():
        return _fail(_model_help("Hand", args.model, HAND_MODEL_URL))
    if use_eyes and not args.face_model.exists():
        return _fail(_model_help("Face", args.face_model, FACE_MODEL_URL))
    backend = None
    if not args.dry_run:
        try:
            backend = _backend(args.backend)
        except RuntimeError as error:
            return _fail(error)

    signal.signal(signal.SIGTERM, _interrupt)
    with contextlib.ExitStack() as stack:
        try:
            cap = open_camera(args.camera)
        except RuntimeError as error:
            return _fail(error)
        stack.callback(cap.release)
        hands = faces = None
        if use_hand:
            hands = HandTracker(args.model)
            stack.callback(hands.close)
        if use_eyes:
            faces = FaceTracker(args.face_model)
            stack.callback(faces.close)
        pipeline = Pipeline(
            hands=hands,
            engine=TouchEngine(config) if use_hand else None,
            faces=faces,
            model=saved.model if use_eyes else None,
        )
        try:
            # Last, so that nothing can reach the desktop before the rest is ready.
            if backend == "mutter":
                sink = mutter.MutterSink()
            else:
                sink = PrintSink() if args.dry_run else DeviceSink()
        except mutter.MutterError as error:
            return _fail(error)
        stack.callback(sink.close)
        if args.preview:
            stack.callback(cv2.destroyAllWindows)

        doing = []
        if use_eyes:
            miss = calibrate.expected_miss_cm(saved.model)
            doing.append(f"Your eyes move the pointer (calibrated {saved.created}; typical miss about {miss:.1f} cm).")
        if use_hand:
            doing.append("Pinch thumb and index finger to touch.")
        print("AirTouch is running.", *doing, "Ctrl+C stops it.")
        if args.mode == "auto" and not use_eyes:
            print("Eye tracking is off until you calibrate: uv run airtouch --calibrate")
        if backend == "mutter":
            print(_MUTTER_NOTE)

        try:
            for frame, now in frames(cap):
                for event in pipeline.process(frame, now):
                    sink.handle(event)
                if sink.closed:
                    print("AirTouch stopped: GNOME ended its input session (the mark in the top bar was clicked, or the screen locked).")
                    return 0
                if args.preview and not _show_preview(frame, pipeline):
                    return 0
        except KeyboardInterrupt:
            return 0
        except mutter.SessionClosed as error:
            print(f"AirTouch stopped: {error}.")
            return 0
        except mutter.MutterError as error:
            return _fail(error)
    return _fail("the camera stopped delivering frames")


def run_calibration(args: argparse.Namespace) -> int:
    """Show the calibration screen and save what it finds."""
    if not args.face_model.exists():
        return _fail(_model_help("Face", args.face_model, FACE_MODEL_URL))
    signal.signal(signal.SIGTERM, _interrupt)
    with contextlib.ExitStack() as stack:
        try:
            cap = open_camera(args.camera)
        except RuntimeError as error:
            return _fail(error)
        stack.callback(cap.release)
        faces = FaceTracker(args.face_model)
        stack.callback(faces.close)
        try:
            return calibrate.run(cap, faces, screen_size_mm())
        except KeyboardInterrupt:
            return _fail("Calibration cancelled. Nothing was saved.")
        except RuntimeError as error:
            return _fail(error)


def _watch(
    cap: cv2.VideoCapture, hands: HandTracker | None, faces: FaceTracker | None
) -> tuple[list[float], np.ndarray | None, Hand | None, list[Face | None]]:
    """Read the camera for a moment. Returns when each frame arrived, the last
    frame, the hand in it, and the face in every frame."""
    times: list[float] = []
    seen: list[Face | None] = []
    frame = None
    while not times or times[-1] - times[0] < _CHECK_S:
        ok, latest = cap.read()
        if not ok:
            break
        frame = latest
        times.append(time.monotonic())
        seen.append(faces.detect(frame, times[-1]) if faces is not None else None)
    hand = hands.detect(frame, times[-1]) if hands is not None and frame is not None else None
    return times, frame, hand, seen


def _describe_faces(seen: list[Face | None]) -> str:
    found = [face for face in seen if face is not None]
    if not found:
        return "runs (no face in view right now)"
    x = sum((face.eyes[0].iris[0] + face.eyes[1].iris[0]) / 2 for face in found) / len(found)
    y = sum((face.eyes[0].iris[1] + face.eyes[1].iris[1]) / 2 for face in found) / len(found)
    centred = 0.2 <= x <= 0.8 and 0.2 <= y <= 0.8
    place = "in the middle of the picture" if centred else "near the edge of the picture: move, or tilt the screen"
    pitch = math.degrees(sum(face.sample.pitch for face in found) / len(found))
    angle = f"about {abs(pitch):.0f} degrees {'below' if pitch < 0 else 'above'}"
    return f"face seen in {len(found)} of {len(seen)} frames, {place}, from {angle}"


def check(args: argparse.Namespace) -> int:
    """Verify each part the app depends on, and say how to fix what is missing."""
    ok = True

    def report(passed: bool | None, what: str, detail: object) -> None:
        """`passed` None means not set up, which is not a failure."""
        nonlocal ok
        ok = ok and passed is not False
        print(f"{ {True: 'ok  ', False: 'FAIL', None: '--  '}[passed]}  {what}: {detail}")

    def loaded(what: str, tracker: type, model: Path, url: str) -> HandTracker | FaceTracker | None:
        if not model.exists():
            report(False, f"{what.lower()} model", f"missing\n{_model_help(what, model, url)}")
            return None
        try:
            instance = tracker(model)
        except Exception as error:  # MediaPipe raises several unrelated types
            report(False, f"{what.lower()} model", f"failed to load: {error}")
            return None
        report(True, f"{what.lower()} model", model)
        return instance

    with contextlib.ExitStack() as stack:
        hands = loaded("Hand", HandTracker, args.model, HAND_MODEL_URL)
        faces = loaded("Face", FaceTracker, args.face_model, FACE_MODEL_URL)
        for tracker in (hands, faces):
            if tracker is not None:
                stack.callback(tracker.close)
        try:
            cap = open_camera(args.camera)
        except RuntimeError as error:
            report(False, "camera", error)
        else:
            try:
                times, frame, hand, seen = _watch(cap, hands, faces)
            finally:
                cap.release()
            if frame is None:
                report(False, "camera", "opened, but no frame was delivered")
            else:
                height, width = frame.shape[:2]
                rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
                slow = " (this camera slows down in dim light)" if rate < 24 else ""
                report(True, "camera", f"{width}x{height}, delivering {rate:.0f} frames a second{slow}")
                if hands is not None:
                    in_view = "a hand is in view" if hand else "no hand in view right now"
                    report(True, "hand tracking", f"runs ({in_view})")
                if faces is not None:
                    report(True, "face tracking", _describe_faces(seen))

    try:
        saved = calibrate.load()
    except ValueError as error:
        report(False, "eye calibration", error)
    else:
        if saved is None:
            report(None, "eye calibration", "none yet. Make one with: uv run airtouch --calibrate")
        else:
            miss = calibrate.expected_miss_cm(saved.model)
            report(True, "eye calibration", f"made {saved.created}; typical miss about {miss:.1f} cm")

    through_gnome = False
    if mutter.available():
        try:
            mutter.MutterSink().close()
            through_gnome = True
            report(True, "input through GNOME", "works, no setup needed (the orange mark in the top bar is this check)")
        except mutter.MutterError as error:
            report(False, "input through GNOME", error)
    else:
        report(None, "input through GNOME", "not offered by this desktop")
    if os.access(uinput.UINPUT_PATH, os.W_OK):
        try:
            DeviceSink().close()
            report(True, "virtual input devices", "touchscreen and pointer can be created")
        except OSError as error:
            report(False, "virtual input devices", error)
    elif through_gnome:
        report(None, "virtual input devices", "not set up, and not needed on this desktop")
    else:
        report(False, "virtual input devices", _UINPUT_HELP)

    return 0 if ok else 1
