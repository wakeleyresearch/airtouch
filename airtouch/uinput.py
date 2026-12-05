"""Virtual input devices through /dev/uinput, in pure Python.

Two devices are provided:

* VirtualTouchscreen: a multi-touch, direct-input device. The desktop treats it
  exactly like a built-in touchscreen.
* VirtualPointer: an absolute pointer, used to show where a touch would land
  while the hand is only hovering.

Positions are passed in as fractions of the screen (0.0 to 1.0). The ioctl
numbers and struct layouts are those of <linux/uinput.h> on x86-64.
"""

from __future__ import annotations

import fcntl
import os
import struct
from collections.abc import Iterable

UINPUT_PATH = "/dev/uinput"

_UI_DEV_CREATE = 0x5501
_UI_DEV_DESTROY = 0x5502
_UI_DEV_SETUP = 0x405C5503
_UI_ABS_SETUP = 0x401C5504
_UI_SET_EVBIT = 0x40045564
_UI_SET_KEYBIT = 0x40045565
_UI_SET_ABSBIT = 0x40045567
_UI_SET_PROPBIT = 0x4004556E

EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
SYN_REPORT = 0
BTN_LEFT = 0x110
BTN_TOUCH = 0x14A
ABS_X, ABS_Y = 0x00, 0x01
ABS_MT_SLOT = 0x2F
ABS_MT_POSITION_X = 0x35
ABS_MT_POSITION_Y = 0x36
ABS_MT_TRACKING_ID = 0x39
INPUT_PROP_DIRECT = 0x01

AXIS_MAX = 32767

_BUS_VIRTUAL = 0x06
_VENDOR = 0x4154  # arbitrary: these devices are not real hardware
_EVENT = struct.Struct("llHHi")  # struct input_event: timeval, type, code, value
_SETUP = struct.Struct("4H80sI")  # struct uinput_setup: input_id, name, ff_effects_max
_ABS_SETUP = struct.Struct("H2x6i")  # struct uinput_abs_setup: code, input_absinfo

Event = tuple[int, int, int]  # (type, code, value)


def _scale(fraction: float) -> int:
    return round(min(max(fraction, 0.0), 1.0) * AXIS_MAX)


class _Device:
    def __init__(
        self,
        name: str,
        product: int,
        keys: Iterable[int],
        axes: dict[int, tuple[int, int]],
        props: Iterable[int] = (),
    ) -> None:
        """Create the device. `axes` maps an axis code to (maximum, units per mm)."""
        self._fd = os.open(UINPUT_PATH, os.O_WRONLY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self._fd, _UI_SET_EVBIT, EV_KEY)
            for key in keys:
                fcntl.ioctl(self._fd, _UI_SET_KEYBIT, key)
            fcntl.ioctl(self._fd, _UI_SET_EVBIT, EV_ABS)
            for code, (maximum, resolution) in axes.items():
                fcntl.ioctl(self._fd, _UI_SET_ABSBIT, code)
                absinfo = _ABS_SETUP.pack(code, 0, 0, maximum, 0, 0, resolution)
                fcntl.ioctl(self._fd, _UI_ABS_SETUP, absinfo)
            for prop in props:
                fcntl.ioctl(self._fd, _UI_SET_PROPBIT, prop)
            setup = _SETUP.pack(_BUS_VIRTUAL, _VENDOR, product, 1, name.encode(), 0)
            fcntl.ioctl(self._fd, _UI_DEV_SETUP, setup)
            fcntl.ioctl(self._fd, _UI_DEV_CREATE)
        except BaseException:
            os.close(self._fd)
            raise

    def _emit(self, events: Iterable[Event]) -> None:
        """Send the events as one atomic frame."""
        frame = [*events, (EV_SYN, SYN_REPORT, 0)]
        os.write(self._fd, b"".join(_EVENT.pack(0, 0, *event) for event in frame))

    def close(self) -> None:
        if self._fd < 0:
            return
        try:
            fcntl.ioctl(self._fd, _UI_DEV_DESTROY)
        finally:
            os.close(self._fd)
            self._fd = -1


class VirtualTouchscreen(_Device):
    SLOTS = 2

    def __init__(self, size_mm: tuple[int, int]) -> None:
        """`size_mm` is the physical screen size; the desktop uses it to pick
        which monitor this touchscreen belongs to."""
        res_x = round(AXIS_MAX / size_mm[0])
        res_y = round(AXIS_MAX / size_mm[1])
        super().__init__(
            "airtouch virtual touchscreen",
            product=1,
            keys=[BTN_TOUCH],
            axes={
                ABS_X: (AXIS_MAX, res_x),
                ABS_Y: (AXIS_MAX, res_y),
                ABS_MT_SLOT: (self.SLOTS - 1, 0),
                ABS_MT_TRACKING_ID: (65535, 0),
                ABS_MT_POSITION_X: (AXIS_MAX, res_x),
                ABS_MT_POSITION_Y: (AXIS_MAX, res_y),
            },
            props=[INPUT_PROP_DIRECT],
        )
        self._active: set[int] = set()
        self._next_id = 0

    def _position(self, x: float, y: float, slot: int) -> list[Event]:
        px, py = _scale(x), _scale(y)
        events = [(EV_ABS, ABS_MT_POSITION_X, px), (EV_ABS, ABS_MT_POSITION_Y, py)]
        # Single-touch consumers follow the first contact only.
        if slot == min(self._active | {slot}):
            events += [(EV_ABS, ABS_X, px), (EV_ABS, ABS_Y, py)]
        return events

    def down(self, x: float, y: float, slot: int = 0) -> None:
        if slot in self._active:
            self.move(x, y, slot)
            return
        events = [
            (EV_ABS, ABS_MT_SLOT, slot),
            (EV_ABS, ABS_MT_TRACKING_ID, self._next_id),
            *self._position(x, y, slot),
        ]
        self._next_id = (self._next_id + 1) % 65536
        if not self._active:
            events.append((EV_KEY, BTN_TOUCH, 1))
        self._active.add(slot)
        self._emit(events)

    def move(self, x: float, y: float, slot: int = 0) -> None:
        if slot in self._active:
            self._emit([(EV_ABS, ABS_MT_SLOT, slot), *self._position(x, y, slot)])

    def up(self, slot: int = 0) -> None:
        if slot not in self._active:
            return
        self._active.discard(slot)
        events = [(EV_ABS, ABS_MT_SLOT, slot), (EV_ABS, ABS_MT_TRACKING_ID, -1)]
        if not self._active:
            events.append((EV_KEY, BTN_TOUCH, 0))
        self._emit(events)


class VirtualPointer(_Device):
    def __init__(self) -> None:
        # The button is never pressed; it is what makes the desktop classify
        # this as an absolute mouse rather than ignore it.
        super().__init__(
            "airtouch hover pointer",
            product=2,
            keys=[BTN_LEFT],
            axes={ABS_X: (AXIS_MAX, 0), ABS_Y: (AXIS_MAX, 0)},
        )

    def move(self, x: float, y: float) -> None:
        self._emit([(EV_ABS, ABS_X, _scale(x)), (EV_ABS, ABS_Y, _scale(y))])
