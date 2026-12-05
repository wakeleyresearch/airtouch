import os
import struct
import unittest
from unittest import mock

from airtouch import uinput
from airtouch.uinput import (
    ABS_MT_POSITION_X,
    ABS_MT_POSITION_Y,
    ABS_MT_SLOT,
    ABS_MT_TRACKING_ID,
    ABS_X,
    ABS_Y,
    AXIS_MAX,
    BTN_LEFT,
    BTN_TOUCH,
    EV_ABS,
    EV_KEY,
    EV_SYN,
    INPUT_PROP_DIRECT,
    SYN_REPORT,
)

SYN = (EV_SYN, SYN_REPORT, 0)


class FakeUInput:
    """Stands in for /dev/uinput: records ioctls and captures written events."""

    def __init__(self, case: unittest.TestCase) -> None:
        self._read_fd, write_fd = os.pipe()
        os.set_blocking(self._read_fd, False)
        case.addCleanup(os.close, self._read_fd)
        self.ioctls: list[tuple] = []
        for target, replacement in (
            ("os.open", lambda path, flags: write_fd),
            ("fcntl.ioctl", lambda fd, request, arg=0: self.ioctls.append((request, arg))),
        ):
            patcher = mock.patch(f"airtouch.uinput.{target}", replacement)
            patcher.start()
            case.addCleanup(patcher.stop)

    def events(self) -> list[tuple[int, int, int]]:
        """Events written since the last call, as (type, code, value)."""
        try:
            data = os.read(self._read_fd, 65536)
        except BlockingIOError:
            return []
        return [event[2:] for event in struct.iter_unpack("llHHi", data)]


class VirtualTouchscreenTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeUInput(self)
        self.touch = uinput.VirtualTouchscreen((302, 189))
        self.addCleanup(self.touch.close)

    def test_is_declared_as_a_direct_touch_device_and_created(self):
        self.assertIn((uinput._UI_SET_PROPBIT, INPUT_PROP_DIRECT), self.fake.ioctls)
        self.assertIn((uinput._UI_SET_KEYBIT, BTN_TOUCH), self.fake.ioctls)
        self.assertIn((uinput._UI_SET_ABSBIT, ABS_MT_POSITION_X), self.fake.ioctls)
        self.assertEqual(self.fake.ioctls[-1][0], uinput._UI_DEV_CREATE)

    def test_reports_physical_size_through_axis_resolution(self):
        absinfo = dict(
            struct.unpack("H2x6i", arg)[::6]  # (code, resolution)
            for request, arg in self.fake.ioctls
            if request == uinput._UI_ABS_SETUP
        )
        self.assertEqual(absinfo[ABS_MT_POSITION_X], round(AXIS_MAX / 302))
        self.assertEqual(absinfo[ABS_MT_POSITION_Y], round(AXIS_MAX / 189))

    def test_tap_is_a_complete_contact(self):
        self.touch.down(0.5, 0.25)
        self.touch.up()
        x, y = round(0.5 * AXIS_MAX), round(0.25 * AXIS_MAX)
        self.assertEqual(
            self.fake.events(),
            [
                (EV_ABS, ABS_MT_SLOT, 0),
                (EV_ABS, ABS_MT_TRACKING_ID, 0),
                (EV_ABS, ABS_MT_POSITION_X, x),
                (EV_ABS, ABS_MT_POSITION_Y, y),
                (EV_ABS, ABS_X, x),
                (EV_ABS, ABS_Y, y),
                (EV_KEY, BTN_TOUCH, 1),
                SYN,
                (EV_ABS, ABS_MT_SLOT, 0),
                (EV_ABS, ABS_MT_TRACKING_ID, -1),
                (EV_KEY, BTN_TOUCH, 0),
                SYN,
            ],
        )

    def test_each_contact_gets_a_new_tracking_id(self):
        for _ in range(2):
            self.touch.down(0.5, 0.5)
            self.touch.up()
        ids = [value for _, code, value in self.fake.events() if code == ABS_MT_TRACKING_ID]
        self.assertEqual(ids, [0, -1, 1, -1])

    def test_positions_outside_the_screen_are_clamped(self):
        self.touch.down(1.5, -0.2)
        events = self.fake.events()
        self.assertIn((EV_ABS, ABS_MT_POSITION_X, AXIS_MAX), events)
        self.assertIn((EV_ABS, ABS_MT_POSITION_Y, 0), events)

    def test_move_and_up_without_a_contact_send_nothing(self):
        self.touch.move(0.5, 0.5)
        self.touch.up()
        self.assertEqual(self.fake.events(), [])

    def test_second_contact_does_not_take_over_single_touch_axes(self):
        self.touch.down(0.1, 0.1, slot=0)
        self.fake.events()
        self.touch.down(0.9, 0.9, slot=1)
        sent = [(kind, code) for kind, code, _ in self.fake.events()]
        self.assertIn((EV_ABS, ABS_MT_POSITION_X), sent)
        self.assertNotIn((EV_ABS, ABS_X), sent)
        self.assertNotIn((EV_KEY, BTN_TOUCH), sent)


class VirtualPointerTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeUInput(self)
        self.pointer = uinput.VirtualPointer()
        self.addCleanup(self.pointer.close)

    def test_has_a_mouse_button_and_no_direct_property(self):
        self.assertIn((uinput._UI_SET_KEYBIT, BTN_LEFT), self.fake.ioctls)
        self.assertNotIn(uinput._UI_SET_PROPBIT, [request for request, _ in self.fake.ioctls])

    def test_move_sends_an_absolute_position(self):
        self.pointer.move(1.0, 0.0)
        self.assertEqual(
            self.fake.events(), [(EV_ABS, ABS_X, AXIS_MAX), (EV_ABS, ABS_Y, 0), SYN]
        )


if __name__ == "__main__":
    unittest.main()
