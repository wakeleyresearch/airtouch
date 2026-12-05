"""Command line entry point."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from .face import DEFAULT_MODEL as FACE_MODEL
from .gesture import Config
from .tracker import DEFAULT_MODEL as HAND_MODEL


def _box(text: str) -> tuple[float, float, float, float]:
    try:
        x0, y0, x1, y1 = (float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected four numbers: x0,y0,x1,y1") from None
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise argparse.ArgumentTypeError("need 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return x0, y0, x1, y1


def _camera(text: str) -> int | str:
    return int(text) if text.isdigit() else text


def main(argv: list[str] | None = None) -> int:
    defaults = Config()
    parser = argparse.ArgumentParser(
        prog="airtouch",
        description="AirTouch: your eyes move the pointer, and a pinch in the air is a touch.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="verify camera, models and permissions, then exit")
    action.add_argument(
        "--calibrate",
        action="store_true",
        help="teach AirTouch your eyes: look at dots on the screen for half a minute",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "touch", "eyes", "both"),
        default="auto",
        help="what to track: the hand (touch), the eyes, or both (default: both once the eyes are calibrated)",
    )
    parser.add_argument("--preview", action="store_true", help="show a camera window with what is tracked")
    parser.add_argument("--dry-run", action="store_true", help="track and report, without injecting input")
    parser.add_argument(
        "--backend",
        choices=("auto", "mutter", "uinput"),
        default="auto",
        help="how input reaches the desktop: GNOME's own interface (mutter) or virtual "
        "devices (uinput) (default: mutter where the desktop offers it)",
    )
    parser.add_argument("--camera", type=_camera, default=0, help="camera index or device path (default: 0)")
    parser.add_argument("--model", type=Path, default=HAND_MODEL, help="path to hand_landmarker.task")
    parser.add_argument("--face-model", type=Path, default=FACE_MODEL, help="path to face_landmarker.task")
    parser.add_argument(
        "--box",
        type=_box,
        default=defaults.box,
        metavar="X0,Y0,X1,Y1",
        help="part of the mirrored camera view that the hand maps to the whole screen "
        "(default: %s)" % ",".join(str(n) for n in defaults.box),
    )
    parser.add_argument(
        "--pinch-down",
        type=float,
        default=defaults.pinch_down,
        help="pinch closes below this thumb-to-index gap, as a fraction of palm length (default: %(default)s)",
    )
    parser.add_argument(
        "--pinch-up",
        type=float,
        default=defaults.pinch_up,
        help="pinch opens above this gap (default: %(default)s)",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=defaults.min_cutoff,
        metavar="HZ",
        help="smoothing of the hand's pointer: lower is steadier, higher is snappier (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if args.pinch_down >= args.pinch_up:
        parser.error("--pinch-down must be smaller than --pinch-up")
    if args.smooth <= 0:
        parser.error("--smooth must be positive")

    config = dataclasses.replace(
        defaults,
        box=args.box,
        pinch_down=args.pinch_down,
        pinch_up=args.pinch_up,
        min_cutoff=args.smooth,
    )

    from . import app  # imported late: pulls in OpenCV and MediaPipe

    if args.check:
        return app.check(args)
    if args.calibrate:
        return app.run_calibration(args)
    return app.run(args, config)


if __name__ == "__main__":
    sys.exit(main())
