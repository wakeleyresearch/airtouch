"""The webcam: opening it, reading it, and saying who else has it."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator

import cv2
import numpy as np

# Failed reads in a row after which the camera is taken to have stopped.
_STALLED_AFTER = 30


def users(device: int | str) -> list[str]:
    """Other programs that have the camera open, as "name (pid N)".

    Only one program can read a camera at a time, so this is the usual reason
    it will not open. Programs of other users cannot be seen and are left out.
    """
    wanted = os.path.realpath(f"/dev/video{device}" if isinstance(device, int) else device)
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) == os.getpid():
            continue
        try:
            links = [os.readlink(f"/proc/{pid}/fd/{fd}") for fd in os.listdir(f"/proc/{pid}/fd")]
            if wanted in links:
                with open(f"/proc/{pid}/comm") as comm:
                    found.append(f"{comm.read().strip()} (pid {pid})")
        except OSError:
            continue  # not ours to look at, or it ended meanwhile
    return found


def open_camera(device: int | str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        busy = users(device)
        if busy:
            reason = f"{' and '.join(busy)} is using it, and only one program can read a camera at a time"
        else:
            reason = "it is missing, switched off, or in use by another program"
        raise RuntimeError(f"cannot open camera {device!r}: {reason}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always work on the newest frame
    return cap


def frames(cap: cv2.VideoCapture) -> Iterator[tuple[np.ndarray, float]]:
    """Frames with the monotonic time each arrived, for as long as the camera
    delivers. Ends when it stops delivering."""
    failed = 0
    while failed < _STALLED_AFTER:
        ok, frame = cap.read()
        if ok:
            failed = 0
            yield frame, time.monotonic()
        else:
            failed += 1
