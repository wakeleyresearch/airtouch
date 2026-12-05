import unittest
from collections import deque
from unittest import mock

from jeepney import DBusAddress, HeaderFields, Message, new_error, new_method_return, new_signal

from airtouch import mutter
from airtouch.gesture import Event, Kind

REMOTE_DESKTOP = "/org/gnome/Mutter/RemoteDesktop"
SESSION = "/org/gnome/Mutter/RemoteDesktop/Session/u1"
CAST = "/org/gnome/Mutter/ScreenCast/Session/u1"
STREAM_1 = "/org/gnome/Mutter/ScreenCast/Stream/u1"
STREAM_2 = "/org/gnome/Mutter/ScreenCast/Stream/u2"
DISPLAY_CONFIG = "/org/gnome/Mutter/DisplayConfig"
BUS = "/org/freedesktop/DBus"

SESSION_IFACE = "org.gnome.Mutter.RemoteDesktop.Session"
STREAM_IFACE = "org.gnome.Mutter.ScreenCast.Stream"
SCALE = 1.3333333730697632  # the 133 % setting, as Mutter reports it

UNKNOWN_OBJECT = "org.freedesktop.DBus.Error.UnknownMethod"
FAILED = "org.freedesktop.DBus.Error.Failed"


def monitor(connector: str, builtin: bool) -> tuple:
    return ((connector, "SDC", "0x41aa", "0x00000000"), [], {"is-builtin": ("b", builtin)})


def logical(connector: str, x: int, y: int, scale: float, primary: bool = True) -> tuple:
    return (x, y, scale, 0, primary, [(connector, "SDC", "0x41aa", "0x00000000")], {})


def state(monitors: list, logical_monitors: list, layout_mode: int | None = 1) -> tuple:
    """A GetCurrentState reply, as jeepney hands it over."""
    properties = {} if layout_mode is None else {"layout-mode": ("u", layout_mode)}
    return (1, monitors, logical_monitors, properties)


# What the development laptop reports: a 2880x1800 panel at 133 %, so 2160x1350 layout units.
LAPTOP = state([monitor("eDP-1", True)], [logical("eDP-1", 0, 0, SCALE)])
LAPTOP_LAYOUT = {"eDP-1": (0, 0, 2160, 1350)}


class Refusal(Exception):
    def __init__(self, text: str, name: str = FAILED) -> None:
        self.name, self.text = name, text


class FakeMutter:
    """Stands in for the session bus connection. Answers like Mutter 51 and
    records every call as (object path, method, *arguments)."""

    def __init__(
        self,
        case: unittest.TestCase,
        display: tuple = LAPTOP,
        layout: dict[str, tuple[int, int, int, int]] = LAPTOP_LAYOUT,
        device_types: int | None = 7,
    ) -> None:
        self.display = display
        self.layout = layout  # connector -> x, y, width, height in layout units
        self.device_types = device_types  # None: Mutter is not on the bus
        self.calls: list[tuple] = []
        self.refuse: dict[str, str] = {}  # method -> error text
        self.silent = False
        self.connected = True
        self.alive = self.started = self.has_touchscreen = False
        self.streams: dict[str, str] = {}  # path -> connector
        self._stream_count = 0
        self._subscriptions: list[str] = []
        self._filters: list[tuple] = []
        self._pending: list[Message] = []
        patcher = mock.patch("airtouch.mutter.open_dbus_connection", lambda bus: self)
        patcher.start()
        case.addCleanup(patcher.stop)

    # --- what the desktop can do to a session

    def end_session(self) -> None:
        """The user clicks the indicator, or the screen locks."""
        self.alive = self.started = False
        self.streams.clear()
        self._signal(SESSION, SESSION_IFACE, "Closed")

    def rearrange(self, display: tuple, layout: dict[str, tuple[int, int, int, int]]) -> None:
        """The monitor layout changes; Mutter stops the streams of changed monitors."""
        for path, connector in list(self.streams.items()):
            if layout.get(connector) != self.layout.get(connector):
                del self.streams[path]
        self.display, self.layout = display, layout
        self._signal(DISPLAY_CONFIG, "org.gnome.Mutter.DisplayConfig", "MonitorsChanged")

    def _signal(self, path: str, interface: str, member: str) -> None:
        message = new_signal(DBusAddress(path, interface=interface), member)
        message.header.fields[HeaderFields.sender] = ":1.16"  # always a unique name
        self._pending.append(message)

    def _deliver(self) -> None:
        for message in self._pending:
            fields = message.header.fields
            wanted = (
                f"interface='{fields[HeaderFields.interface]}',member='{fields[HeaderFields.member]}',"
                f"path='{fields[HeaderFields.path]}',type='signal'"
            )
            if wanted not in self._subscriptions:
                continue  # the bus forwards only what AddMatch asked for
            for rule, queue in self._filters:
                if rule.matches(message):
                    queue.append(message)
        self._pending.clear()

    # --- the connection, as jeepney offers it

    def filter(self, rule, *, queue: deque) -> None:
        self._filters.append((rule, queue))

    def recv_messages(self, *, timeout: float) -> None:
        assert timeout == 0, "reading signals must never wait"
        if not self.connected:
            raise ConnectionResetError
        if not self._pending:
            raise TimeoutError
        self._deliver()

    def send_and_get_reply(self, message: Message, *, timeout: float) -> Message:
        assert timeout, "every call needs a time limit"
        if self.silent:
            raise TimeoutError
        self._deliver()
        fields = message.header.fields
        path, method = fields[HeaderFields.path], fields[HeaderFields.member]
        self.calls.append((path, method, *message.body))
        try:
            if method in self.refuse:
                raise Refusal(self.refuse[method])
            body = self._answer(path, method, message.body)
        except Refusal as refusal:
            return new_error(message, refusal.name, "s", (refusal.text,))
        return new_method_return(message, body=body)

    def close(self) -> None:
        self.connected = False
        self.alive = False  # Mutter ends the sessions of a connection that goes away

    def _answer(self, path: str, method: str, body: tuple) -> tuple:
        if method == "AddMatch":
            self._subscriptions.append(body[0])
            return ()
        if method == "Get":
            return (self._property(path, body[1]),)
        if method == "GetCurrentState":
            return self.display
        if path == REMOTE_DESKTOP and method == "CreateSession":
            self.alive = True
            return (SESSION,)
        if method == "CreateSession":
            assert body == ({"remote-desktop-session-id": ("s", "the-session-id")},)
            return (CAST,)
        if path == CAST and method == "RecordMonitor":
            connector, options = body
            assert connector in self.layout and options == {}
            self._stream_count += 1
            stream = f"/org/gnome/Mutter/ScreenCast/Stream/u{self._stream_count}"
            self.streams[stream] = connector
            return (stream,)
        if path.startswith("/org/gnome/Mutter/ScreenCast/Stream/") and method == "Stop":
            if path not in self.streams:
                raise Refusal(f"Object does not exist at path “{path}”", UNKNOWN_OBJECT)
            del self.streams[path]
            return ()
        if path == SESSION:
            return self._session(method, body)
        raise AssertionError(f"unexpected call: {method} on {path}")

    def _property(self, path: str, name: str) -> tuple:
        if name == "SupportedDeviceTypes":
            if self.device_types is None:
                raise Refusal("The name is not activatable", "org.freedesktop.DBus.Error.ServiceUnknown")
            return ("u", self.device_types)
        if name == "SessionId":
            return ("s", "the-session-id")
        x, y, width, height = self.layout[self.streams[path]]
        return ("a{sv}", {"position": ("(ii)", (x, y)), "size": ("(ii)", (width, height))})

    def _session(self, method: str, body: tuple) -> tuple:
        if not self.alive:
            raise Refusal(f"Object does not exist at path “{SESSION}”", UNKNOWN_OBJECT)
        if method == "Start":
            self.started = True
        elif method == "Stop":
            self.end_session()
        elif not self.started:
            raise Refusal("Session not started")
        elif method != "NotifyTouchUp" and body[0] not in self.streams:
            raise Refusal("Unknown stream")
        elif method == "NotifyTouchDown":
            self.has_touchscreen = True  # created on the first touch-down
        elif method.startswith("NotifyTouch") and not self.has_touchscreen:
            raise Refusal("Invalid touch point")
        return ()


class PickMonitorTest(unittest.TestCase):
    def test_scale_is_stream_pixels_per_layout_unit(self):
        self.assertEqual(mutter.pick_monitor(LAPTOP), ("eDP-1", SCALE))

    def test_builtin_panel_is_preferred_over_the_primary_monitor(self):
        display = state(
            [monitor("DP-1", False), monitor("eDP-1", True)],
            [logical("DP-1", 0, 0, 1.0), logical("eDP-1", 2560, 0, 2.0, primary=False)],
        )
        self.assertEqual(mutter.pick_monitor(display), ("eDP-1", 2.0))

    def test_physical_layout_is_already_in_pixels(self):
        display = state([monitor("eDP-1", True)], [logical("eDP-1", 0, 0, 2.0)], layout_mode=2)
        self.assertEqual(mutter.pick_monitor(display), ("eDP-1", 1.0))

    def test_missing_layout_mode_means_logical(self):
        display = state([monitor("eDP-1", True)], [logical("eDP-1", 0, 0, 2.0)], layout_mode=None)
        self.assertEqual(mutter.pick_monitor(display), ("eDP-1", 2.0))

    def test_without_a_builtin_panel_the_primary_monitor_is_used(self):
        display = state(
            [monitor("DP-1", False), monitor("DP-2", False)],
            [logical("DP-1", 0, 0, 1.0, primary=False), logical("DP-2", 1920, 0, 1.5)],
        )
        self.assertEqual(mutter.pick_monitor(display), ("DP-2", 1.5))

    def test_a_switched_off_builtin_panel_is_not_chosen(self):
        display = state([monitor("eDP-1", True), monitor("DP-1", False)], [logical("DP-1", 0, 0, 1.0)])
        self.assertEqual(mutter.pick_monitor(display), ("DP-1", 1.0))

    def test_no_active_monitor_is_an_error(self):
        with self.assertRaises(mutter.MutterError):
            mutter.pick_monitor(state([monitor("eDP-1", True)], []))


class StreamPositionTest(unittest.TestCase):
    def test_fractions_become_stream_pixels(self):
        self.assertEqual(mutter.stream_position(0.5, 0.25, (2880, 1800)), (1440.0, 450.0))
        self.assertEqual(mutter.stream_position(0.0, 0.0, (2880, 1800)), (0.0, 0.0))

    def test_far_edge_stays_inside_the_last_pixel(self):
        self.assertEqual(mutter.stream_position(1.0, 1.0, (2880, 1800)), (2879.0, 1799.0))

    def test_positions_outside_the_screen_are_clamped(self):
        self.assertEqual(mutter.stream_position(-0.2, 1.5, (2880, 1800)), (0.0, 1799.0))


class AvailableTest(unittest.TestCase):
    def test_true_when_mutter_offers_pointer_and_touch(self):
        FakeMutter(self)
        self.assertTrue(mutter.available())

    def test_asks_one_question_and_opens_no_session(self):
        fake = FakeMutter(self)
        mutter.available()
        self.assertEqual(
            fake.calls, [(REMOTE_DESKTOP, "Get", "org.gnome.Mutter.RemoteDesktop", "SupportedDeviceTypes")]
        )
        self.assertFalse(fake.connected)

    def test_false_without_touch_support(self):
        FakeMutter(self, device_types=1 | 2)
        self.assertFalse(mutter.available())

    def test_false_when_mutter_is_not_on_the_bus(self):
        FakeMutter(self, device_types=None)
        self.assertFalse(mutter.available())

    def test_false_without_a_session_bus(self):
        with mock.patch("airtouch.mutter.open_dbus_connection", side_effect=KeyError("DBUS_SESSION_BUS_ADDRESS")):
            self.assertFalse(mutter.available())


class OpeningTest(unittest.TestCase):
    def test_call_sequence(self):
        fake = FakeMutter(self)
        self.addCleanup(mutter.MutterSink().close)
        off = -100 * SCALE
        self.assertEqual(
            fake.calls,
            [
                (REMOTE_DESKTOP, "Get", "org.gnome.Mutter.RemoteDesktop", "SupportedDeviceTypes"),
                (REMOTE_DESKTOP, "CreateSession"),
                (SESSION, "Get", SESSION_IFACE, "SessionId"),
                (BUS, "AddMatch", f"interface='{SESSION_IFACE}',member='Closed',path='{SESSION}',type='signal'"),
                ("/org/gnome/Mutter/ScreenCast", "CreateSession", {"remote-desktop-session-id": ("s", "the-session-id")}),
                (
                    BUS,
                    "AddMatch",
                    f"interface='org.gnome.Mutter.DisplayConfig',member='MonitorsChanged',path='{DISPLAY_CONFIG}',type='signal'",
                ),
                (DISPLAY_CONFIG, "GetCurrentState"),
                (CAST, "RecordMonitor", "eDP-1", {}),
                (STREAM_1, "Get", STREAM_IFACE, "Parameters"),
                (SESSION, "Start"),
                (SESSION, "NotifyTouchDown", STREAM_1, 0, off, off),
                (SESSION, "NotifyTouchUp", 0),
            ],
        )

    def test_first_contact_is_made_outside_the_desktop(self):
        # A panel placed right of another monitor: the corner of the whole
        # desktop is 1920 layout units to its left.
        display = state(
            [monitor("DP-1", False), monitor("eDP-1", True)],
            [logical("DP-1", 0, 0, 1.0), logical("eDP-1", 1920, 0, 1.25, primary=False)],
        )
        fake = FakeMutter(self, display, {"eDP-1": (1920, 0, 2304, 1440)})
        self.addCleanup(mutter.MutterSink().close)
        self.assertIn((SESSION, "NotifyTouchDown", STREAM_1, 0, -2020 * 1.25, -100 * 1.25), fake.calls)

    def test_missing_interface_is_a_clear_error(self):
        fake = FakeMutter(self, device_types=None)
        with self.assertRaisesRegex(mutter.MutterError, "does not offer GNOME's remote-desktop interface"):
            mutter.MutterSink()
        self.assertFalse(fake.connected)

    def test_refusal_carries_mutters_reason(self):
        fake = FakeMutter(self)
        fake.refuse["CreateSession"] = "Session creation inhibited"  # what a locked screen answers
        with self.assertRaisesRegex(mutter.MutterError, "Session creation inhibited"):
            mutter.MutterSink()
        self.assertFalse(fake.connected)

    def test_no_session_bus_is_a_mutter_error(self):
        with mock.patch("airtouch.mutter.open_dbus_connection", side_effect=KeyError("DBUS_SESSION_BUS_ADDRESS")):
            with self.assertRaisesRegex(mutter.MutterError, "session bus"):
                mutter.MutterSink()


class SinkCase(unittest.TestCase):
    display, layout = LAPTOP, LAPTOP_LAYOUT

    def setUp(self):
        self.fake = FakeMutter(self, self.display, self.layout)
        self.sink = mutter.MutterSink()
        self.addCleanup(self.sink.close)
        self.fake.calls.clear()

    def sent(self) -> list[tuple]:
        """Calls on the session since the last look, without the object path."""
        calls = [call[1:] for call in self.fake.calls if call[0] == SESSION]
        self.fake.calls.clear()
        return calls


class EventsTest(SinkCase):
    def test_hover_moves_the_pointer_in_stream_pixels(self):
        self.sink.handle(Event(Kind.HOVER, 0.5, 0.25))
        self.assertEqual(self.sent(), [("NotifyPointerMotionAbsolute", STREAM_1, 1440.0, 450.0)])

    def test_tap_is_a_complete_contact(self):
        self.sink.handle(Event(Kind.DOWN, 0.5, 0.5))
        self.sink.handle(Event(Kind.UP))
        self.assertEqual(self.sent(), [("NotifyTouchDown", STREAM_1, 0, 1440.0, 900.0), ("NotifyTouchUp", 0)])

    def test_drag_is_one_contact(self):
        for event in (Event(Kind.DOWN, 0.25, 0.5), Event(Kind.MOVE, 0.5, 0.5), Event(Kind.MOVE, 0.75, 0.5), Event(Kind.UP)):
            self.sink.handle(event)
        self.assertEqual(
            self.sent(),
            [
                ("NotifyTouchDown", STREAM_1, 0, 720.0, 900.0),
                ("NotifyTouchMotion", STREAM_1, 0, 1440.0, 900.0),
                ("NotifyTouchMotion", STREAM_1, 0, 2160.0, 900.0),
                ("NotifyTouchUp", 0),
            ],
        )

    def test_move_and_up_without_a_contact_send_nothing(self):
        self.sink.handle(Event(Kind.MOVE, 0.5, 0.5))
        self.sink.handle(Event(Kind.UP))
        self.assertEqual(self.sent(), [])

    def test_down_while_down_moves_the_contact(self):
        self.sink.handle(Event(Kind.DOWN, 0.25, 0.5))
        self.sink.handle(Event(Kind.DOWN, 0.5, 0.5))
        self.assertEqual([call[0] for call in self.sent()], ["NotifyTouchDown", "NotifyTouchMotion"])

    def test_touch_in_the_far_corner_stays_on_the_monitor(self):
        self.sink.handle(Event(Kind.DOWN, 1.0, 1.0))
        self.assertEqual(self.sent(), [("NotifyTouchDown", STREAM_1, 0, 2879.0, 1799.0)])

    def test_pointer_still_moves_during_a_touch(self):
        self.sink.handle(Event(Kind.DOWN, 0.5, 0.5))
        self.sink.handle(Event(Kind.HOVER, 0.25, 0.25))
        self.assertEqual(self.sent()[-1], ("NotifyPointerMotionAbsolute", STREAM_1, 720.0, 450.0))

    def test_unanswered_call_is_a_mutter_error(self):
        self.fake.silent = True
        with self.assertRaisesRegex(mutter.MutterError, "did not answer"):
            self.sink.handle(Event(Kind.HOVER, 0.5, 0.5))


class IntegerScaleTest(SinkCase):
    # A 3840x2400 panel at 200 %.
    display = state([monitor("eDP-1", True)], [logical("eDP-1", 0, 0, 2.0)])
    layout = {"eDP-1": (0, 0, 1920, 1200)}

    def test_positions_are_in_panel_pixels(self):
        self.sink.handle(Event(Kind.HOVER, 0.5, 0.5))
        self.assertEqual(self.sent(), [("NotifyPointerMotionAbsolute", STREAM_1, 1920.0, 1200.0)])


class PhysicalLayoutTest(SinkCase):
    # Same panel with Mutter laying out in pixels: the scale no longer enters.
    display = state([monitor("eDP-1", True)], [logical("eDP-1", 0, 0, 2.0)], layout_mode=2)
    layout = {"eDP-1": (0, 0, 3840, 2400)}

    def test_positions_are_in_panel_pixels(self):
        self.sink.handle(Event(Kind.HOVER, 0.5, 0.5))
        self.assertEqual(self.sent(), [("NotifyPointerMotionAbsolute", STREAM_1, 1920.0, 1200.0)])


class SecondMonitorTest(SinkCase):
    display = state(
        [monitor("DP-1", False), monitor("eDP-1", True)],
        [logical("DP-1", 0, 0, 1.0), logical("eDP-1", 1920, 0, 1.25, primary=False)],
    )
    layout = {"DP-1": (0, 0, 1920, 1080), "eDP-1": (1920, 0, 2304, 1440)}

    def test_fractions_cover_the_builtin_panel_only(self):
        self.sink.handle(Event(Kind.HOVER, 0.0, 0.0))
        self.sink.handle(Event(Kind.HOVER, 0.5, 0.5))
        self.assertEqual(
            self.sent(),
            [
                ("NotifyPointerMotionAbsolute", STREAM_1, 0.0, 0.0),
                ("NotifyPointerMotionAbsolute", STREAM_1, 1440.0, 900.0),
            ],
        )


class ClosingTest(SinkCase):
    def test_close_lifts_the_touch_and_stops_the_session(self):
        self.sink.handle(Event(Kind.DOWN, 0.5, 0.5))
        self.sent()
        self.sink.close()
        self.assertEqual(self.sent(), [("NotifyTouchUp", 0), ("Stop",)])
        self.assertFalse(self.fake.connected)

    def test_close_without_a_touch_only_stops(self):
        self.sink.close()
        self.assertEqual(self.sent(), [("Stop",)])

    def test_close_twice_is_harmless(self):
        self.sink.close()
        self.sink.close()
        self.assertEqual(self.sent(), [("Stop",)])

    def test_close_after_the_desktop_ended_the_session_still_disconnects(self):
        self.sink.handle(Event(Kind.DOWN, 0.5, 0.5))
        self.fake.end_session()
        self.sink.close()
        self.assertFalse(self.fake.connected)

    def test_close_with_an_unresponsive_shell_still_disconnects(self):
        self.fake.silent = True
        self.sink.close()
        self.assertFalse(self.fake.connected)


class EndedByDesktopTest(SinkCase):
    def test_closed_is_false_while_the_session_runs(self):
        self.assertFalse(self.sink.closed)

    def test_closed_turns_true_without_sending_anything(self):
        self.fake.end_session()
        self.assertTrue(self.sink.closed)
        self.assertEqual(self.fake.calls, [])

    def test_next_event_raises_session_closed(self):
        self.fake.end_session()
        with self.assertRaises(mutter.SessionClosed):
            self.sink.handle(Event(Kind.HOVER, 0.5, 0.5))
        self.assertEqual(self.fake.calls, [])

    def test_ending_is_noticed_even_if_the_signal_was_missed(self):
        self.fake.alive = False
        with self.assertRaisesRegex(mutter.SessionClosed, "Object does not exist"):
            self.sink.handle(Event(Kind.HOVER, 0.5, 0.5))

    def test_a_lost_bus_counts_as_closed(self):
        self.fake.connected = False
        self.assertTrue(self.sink.closed)

    def test_closed_is_true_after_close(self):
        self.sink.close()
        self.assertTrue(self.sink.closed)


class LayoutChangeTest(SinkCase):
    # The panel is switched to 1920x1200 at 100 %.
    smaller = state([monitor("eDP-1", True)], [logical("eDP-1", 0, 0, 1.0)])
    smaller_layout = {"eDP-1": (0, 0, 1920, 1200)}

    def test_monitors_changed_records_the_monitor_afresh(self):
        self.fake.rearrange(self.smaller, self.smaller_layout)
        self.sink.handle(Event(Kind.HOVER, 0.5, 0.5))
        self.assertEqual(
            self.fake.calls,
            [
                (STREAM_1, "Stop"),  # refused: Mutter stopped it already
                (DISPLAY_CONFIG, "GetCurrentState"),
                (CAST, "RecordMonitor", "eDP-1", {}),
                (STREAM_2, "Get", STREAM_IFACE, "Parameters"),
                (SESSION, "NotifyPointerMotionAbsolute", STREAM_2, 960.0, 600.0),
            ],
        )

    def test_a_stream_that_survived_the_change_is_stopped(self):
        # Another monitor was plugged in; the panel itself did not change.
        display = state(
            [monitor("eDP-1", True), monitor("DP-1", False)],
            [logical("eDP-1", 0, 0, SCALE), logical("DP-1", 2160, 0, 1.0, primary=False)],
        )
        self.fake.rearrange(display, {**LAPTOP_LAYOUT, "DP-1": (2160, 0, 1920, 1080)})
        self.sink.handle(Event(Kind.HOVER, 0.5, 0.5))
        self.assertEqual(list(self.fake.streams), [STREAM_2])
        self.assertEqual(self.sent()[-1], ("NotifyPointerMotionAbsolute", STREAM_2, 1440.0, 900.0))

    def test_an_event_that_hits_a_vanished_stream_is_sent_again(self):
        self.fake.streams.clear()  # the change has happened; its signal is still on the way
        self.sink.handle(Event(Kind.HOVER, 0.5, 0.5))
        self.assertEqual(
            self.sent(),
            [
                ("NotifyPointerMotionAbsolute", STREAM_1, 1440.0, 900.0),
                ("NotifyPointerMotionAbsolute", STREAM_2, 1440.0, 900.0),
            ],
        )

    def test_a_contact_continues_across_the_change(self):
        self.sink.handle(Event(Kind.DOWN, 0.5, 0.5))
        self.fake.rearrange(self.smaller, self.smaller_layout)
        self.sink.handle(Event(Kind.MOVE, 0.25, 0.5))
        self.sink.handle(Event(Kind.UP))
        self.assertEqual(
            self.sent(),
            [
                ("NotifyTouchDown", STREAM_1, 0, 1440.0, 900.0),
                ("NotifyTouchMotion", STREAM_2, 0, 480.0, 600.0),
                ("NotifyTouchUp", 0),
            ],
        )


if __name__ == "__main__":
    unittest.main()
