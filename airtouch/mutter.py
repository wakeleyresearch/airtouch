"""Pointer and touch through GNOME's own input-injection interface. No root needed.

Mutter, GNOME's compositor, lets a program in the desktop session open a
"remote desktop" session on the session bus and send it input. Absolute
positions are given relative to a screen-cast stream of the monitor they are
on, so one is recorded alongside; nobody reads it, and an unread stream is
never filled. While the session runs GNOME shows its screen-sharing indicator
in the top bar, and clicking that ends the session.

This is Mutter's private interface (GNOME Remote Desktop and the desktop portal
are built on it), spoken here as GNOME 51 speaks it.
"""

from __future__ import annotations

import contextlib
from collections import deque

from jeepney import DBusAddress, DBusErrorResponse, MatchRule, Message, message_bus, new_method_call
from jeepney.io.blocking import DBusConnection, open_dbus_connection
from jeepney.wrappers import unwrap_msg

from .gesture import Event, Kind

_REMOTE_DESKTOP = "org.gnome.Mutter.RemoteDesktop"
_SESSION = "org.gnome.Mutter.RemoteDesktop.Session"
_SCREEN_CAST = "org.gnome.Mutter.ScreenCast"
_CAST_SESSION = "org.gnome.Mutter.ScreenCast.Session"
_STREAM = "org.gnome.Mutter.ScreenCast.Stream"
_DISPLAY_CONFIG = "org.gnome.Mutter.DisplayConfig"
_PROPERTIES = "org.freedesktop.DBus.Properties"

_POINTER_AND_TOUCH = 2 | 4  # bits of RemoteDesktop.SupportedDeviceTypes
_LAYOUT_LOGICAL = 1  # DisplayConfig "layout-mode": monitors are laid out in scaled units
_SLOT = 0  # one contact
_OFFSCREEN = 100  # layout units beyond the desktop's top-left corner, where no monitor can be
_REPLY_TIMEOUT_S = 2.0

_ENDED = "GNOME ended the input session: it was stopped from the top bar, or the screen was locked"


class MutterError(RuntimeError):
    """GNOME's input-injection interface is not available, or stopped working."""


class SessionClosed(MutterError):
    """The desktop ended the session. A new MutterSink starts another one."""


class _Refused(MutterError):
    """Mutter answered a call with an error; the text is Mutter's own."""


def _connect() -> DBusConnection:
    try:
        return open_dbus_connection(bus="SESSION")
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        raise MutterError(f"cannot reach the session bus: {error!r}") from None


def _request(conn: DBusConnection, message: Message) -> tuple:
    """Send a method call and wait for the answer.

    Waiting takes a fraction of a millisecond, keeps events in order, and is
    how a session that no longer exists is noticed at once.
    """
    try:
        return unwrap_msg(conn.send_and_get_reply(message, timeout=_REPLY_TIMEOUT_S))
    except DBusErrorResponse as error:
        raise _Refused(str(error.data[0]) if error.data else error.name) from None
    except TimeoutError:
        raise MutterError("GNOME Shell did not answer") from None
    except OSError as error:
        raise MutterError(f"lost the session bus: {error}") from None


def _call(
    conn: DBusConnection,
    bus_name: str,
    path: str,
    interface: str,
    method: str,
    signature: str | None = None,
    body: tuple = (),
) -> tuple:
    address = DBusAddress(path, bus_name=bus_name, interface=interface)
    return _request(conn, new_method_call(address, method, signature, body))


def _get(conn: DBusConnection, bus_name: str, path: str, interface: str, name: str) -> object:
    """Read one property. The reply is a variant: a (signature, value) pair."""
    return _call(conn, bus_name, path, _PROPERTIES, "Get", "ss", (interface, name))[0][1]


def _offers_pointer_and_touch(conn: DBusConnection) -> bool:
    try:
        types = _get(conn, _REMOTE_DESKTOP, "/org/gnome/Mutter/RemoteDesktop", _REMOTE_DESKTOP, "SupportedDeviceTypes")
    except MutterError:
        return False
    return types & _POINTER_AND_TOUCH == _POINTER_AND_TOUCH


def available() -> bool:
    """Whether the running desktop offers this route, with pointer and touch.

    Cheap, a millisecond or so: one question on the session bus. It opens no
    session, so nothing appears on screen.
    """
    try:
        conn = _connect()
    except MutterError:
        return False
    try:
        return _offers_pointer_and_touch(conn)
    finally:
        conn.close()


def pick_monitor(state: tuple) -> tuple[str, float]:
    """Choose the monitor to drive, from the reply to DisplayConfig.GetCurrentState.

    Returns its connector and the number of stream pixels per layout unit. The
    built-in panel is preferred, because the camera sits on it; a desktop
    without one gets its primary monitor.
    """
    _serial, monitors, logical_monitors, properties = state
    # Variants arrive as (signature, value) pairs.
    builtin = {monitor[0][0] for monitor in monitors if monitor[2].get("is-builtin", ("b", False))[1]}
    # Mutter documents a missing layout-mode as logical. In physical mode the
    # layout is already in pixels.
    scaled = properties.get("layout-mode", ("u", _LAYOUT_LOGICAL))[1] == _LAYOUT_LOGICAL
    primary = None
    for _x, _y, scale, _transform, is_primary, members, _properties in logical_monitors:
        connectors = [member[0] for member in members]
        own = [connector for connector in connectors if connector in builtin]
        if own:
            return own[0], scale if scaled else 1.0
        if is_primary:
            primary = (connectors[0], scale if scaled else 1.0)
    if primary is None:
        raise MutterError("no monitor is switched on")
    return primary


def stream_position(u: float, v: float, size: tuple[int, int]) -> tuple[float, float]:
    """Screen fraction to stream pixels.

    Kept off the far edge: a touch exactly on it is outside the monitor and
    reaches nothing.
    """
    width, height = size
    x = min(max(u, 0.0), 1.0) * width
    y = min(max(v, 0.0), 1.0) * height
    return min(x, width - 1.0), min(y, height - 1.0)


class MutterSink:
    """Sends events to the desktop through a Mutter remote-desktop session.

    Shaped like app.DeviceSink. handle() raises SessionClosed once the desktop
    has ended the session; `closed` tells without sending anything.
    """

    def __init__(self) -> None:
        self._conn: DBusConnection | None = _connect()
        self._ended: deque[Message] = deque(maxlen=1)  # the session's Closed signal
        self._rearranged: deque[Message] = deque(maxlen=1)  # DisplayConfig's MonitorsChanged
        self._stream = ""
        self._touching = False
        try:
            self._open()
        except BaseException as error:
            self._conn.close()
            if isinstance(error, _Refused):
                raise MutterError(f"GNOME refused an input session: {error}") from None
            raise

    def _open(self) -> None:
        conn = self._conn
        if not _offers_pointer_and_touch(conn):
            raise MutterError("this desktop does not offer GNOME's remote-desktop interface with pointer and touch")
        self._session = _call(conn, _REMOTE_DESKTOP, "/org/gnome/Mutter/RemoteDesktop", _REMOTE_DESKTOP, "CreateSession")[0]
        session_id = _get(conn, _REMOTE_DESKTOP, self._session, _SESSION, "SessionId")
        self._collect(_SESSION, "Closed", self._session, self._ended)
        # A screen-cast session created with this id belongs to the
        # remote-desktop session: it starts and ends with it.
        options = {"remote-desktop-session-id": ("s", session_id)}
        self._cast = _call(conn, _SCREEN_CAST, "/org/gnome/Mutter/ScreenCast", _SCREEN_CAST, "CreateSession", "a{sv}", (options,))[0]
        self._collect(_DISPLAY_CONFIG, "MonitorsChanged", "/org/gnome/Mutter/DisplayConfig", self._rearranged)
        self._record()
        self._session_call("Start")
        # Mutter creates the virtual touchscreen on the first touch-down. On a
        # machine with no real one, that is also when applications learn that
        # touch exists: too late for them to receive that contact. So make
        # the first contact here, where no monitor is.
        self._session_call("NotifyTouchDown", "sudd", self._stream, _SLOT, *self._offscreen)
        self._session_call("NotifyTouchUp", "u", _SLOT)

    def _collect(self, interface: str, signal: str, path: str, queue: deque[Message]) -> None:
        """Have a signal put in `queue` whenever the connection is read."""
        rule = MatchRule(type="signal", interface=interface, member=signal, path=path)
        self._conn.filter(rule, queue=queue)
        _request(self._conn, message_bus.AddMatch(rule))

    def _record(self) -> None:
        """Record the monitor to drive and note its geometry.

        Mutter takes absolute positions in the pixels of such a stream and
        converts them itself: position / scale + the monitor's place in the
        layout. Done again whenever the layout changes.
        """
        conn = self._conn
        if self._stream:
            # Usually gone already: Mutter stops the stream of a monitor that changed.
            with contextlib.suppress(_Refused):
                _call(conn, _SCREEN_CAST, self._stream, _STREAM, "Stop")
        state = _call(conn, _DISPLAY_CONFIG, "/org/gnome/Mutter/DisplayConfig", _DISPLAY_CONFIG, "GetCurrentState")
        connector, scale = pick_monitor(state)
        self._stream = _call(conn, _SCREEN_CAST, self._cast, _CAST_SESSION, "RecordMonitor", "sa{sv}", (connector, {}))[0]
        parameters = _get(conn, _SCREEN_CAST, self._stream, _STREAM, "Parameters")
        (x, y), (width, height) = parameters["position"][1], parameters["size"][1]  # in layout units
        self._size = (round(width * scale), round(height * scale))
        self._offscreen = (-(x + _OFFSCREEN) * scale, -(y + _OFFSCREEN) * scale)

    def _session_call(self, method: str, signature: str | None = None, *arguments: object) -> None:
        _call(self._conn, _REMOTE_DESKTOP, self._session, _SESSION, method, signature, arguments)

    @property
    def closed(self) -> bool:
        """True once the session is over, ended by the desktop or closed here.

        Reads what has arrived on the bus without waiting, so it can be asked
        every frame.
        """
        if self._conn is None:
            return True
        try:
            while True:
                self._conn.recv_messages(timeout=0)
        except TimeoutError:
            pass
        except OSError:
            return True  # the bus itself is gone
        return bool(self._ended)

    def handle(self, event: Event) -> None:
        if self.closed:
            raise SessionClosed(_ENDED)
        if self._rearranged:
            self._rearranged.clear()
            self._record()
        try:
            self._send(event)
        except _Refused as error:
            if str(error) != "Unknown stream":
                raise SessionClosed(f"{_ENDED} ({error})") from None
            # The monitor changed a moment ago and took its stream with it.
            self._record()
            self._send(event)

    def _send(self, event: Event) -> None:
        position = stream_position(event.x, event.y, self._size)
        if event.kind is Kind.HOVER:
            self._session_call("NotifyPointerMotionAbsolute", "sdd", self._stream, *position)
        elif event.kind is Kind.DOWN and not self._touching:
            self._session_call("NotifyTouchDown", "sudd", self._stream, _SLOT, *position)
            self._touching = True
        elif event.kind is Kind.UP:
            if self._touching:
                self._touching = False
                self._session_call("NotifyTouchUp", "u", _SLOT)
        elif self._touching:  # MOVE, or a DOWN while already down
            self._session_call("NotifyTouchMotion", "sudd", self._stream, _SLOT, *position)

    def close(self) -> None:
        """Lift any touch and end the session.

        Mutter also ends a session when the bus connection that created it
        goes away, so a killed process leaves nothing behind.
        """
        if self._conn is None:
            return
        try:
            if self._touching:
                self._session_call("NotifyTouchUp", "u", _SLOT)
            self._session_call("Stop")
        except MutterError:
            pass  # the desktop ended it first
        finally:
            self._conn.close()
            self._conn = None
