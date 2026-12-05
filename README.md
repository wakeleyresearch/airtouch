# AirTouch

Camera-based input for Linux: your eyes move the pointer, and a pinch in the
air is a touch. It needs only the laptop's own webcam.

- **Eyes.** After a half-minute calibration, the pointer jumps to wherever your
  gaze comes to rest. It then stays put, so you can nudge it with the touchpad
  without it being pulled back.
- **Hand.** Hold a hand up in front of the screen and the pointer follows the
  spot between your thumb and index fingertip. Pinch them together for touch
  down, move while pinched to drag or scroll, open them for touch up.
- **Together.** While a hand is in view it alone moves the pointer. When it
  leaves, the eyes take over again the next time they settle somewhere new.

This is touch in the air, not on the glass: the webcam cannot see a finger
resting on the screen. The gaze estimate is coarse, off by centimetres rather
than millimetres, so the eyes get the pointer to the right area and the hand or
touchpad does the fine work.

## Requirements

- Linux with a webcam, on a laptop whose camera sits at the top centre of the
  screen.
- [uv](https://docs.astral.sh/uv/). It installs the pinned Python (3.12) and
  the dependencies on first run. MediaPipe has no wheels for Python 3.13 or
  later.
- GNOME for the no-setup input backend. Other desktops use virtual input
  devices, which need the one-time step below.

## Quick start

    uv run airtouch --check       # verify camera, models, calibration and input access
    uv run airtouch --calibrate   # teach AirTouch your eyes (about half a minute)
    uv run airtouch               # run

Stop with Ctrl+C, or `q` in the preview window.

Without a calibration AirTouch runs with the hand only. Once one exists it
uses both.

## Calibrating the eyes

`uv run airtouch --calibrate` opens a fullscreen window. Press Space, then look
at a dot as it appears in nine places, slowly turning your head a little while
you do. Afterwards a ring shows where the pointer would go so you can judge the
result, and AirTouch reports the typical miss in centimetres.

Sit the way you normally do, with light on your face. Esc cancels and saves
nothing.

The result is kept in `~/.config/airtouch/gaze.json` (or under
`$XDG_CONFIG_HOME`). Only the fitted numbers are saved. No camera picture is
ever stored.

## Options

`uv run airtouch --help` lists everything. The ones that matter most:

| Option | What it does |
| --- | --- |
| `--mode auto\|touch\|eyes\|both` | What to track. `auto` is the hand alone until the eyes are calibrated, then both. |
| `--preview` | Show a camera window with what is being tracked. |
| `--dry-run` | Track and print what would happen, without injecting input. |
| `--backend auto\|mutter\|uinput` | How input reaches the desktop (see below). |
| `--camera N` | Camera index or device path. |
| `--box x0,y0,x1,y1` | The part of the mirrored camera view that the hand maps to the whole screen. |
| `--pinch-down` / `--pinch-up` | How closed / open the pinch must be, as a fraction of palm length. |
| `--smooth HZ` | Smoothing of the hand's pointer: lower is steadier, higher is snappier. |

## How input reaches the desktop

**GNOME (`mutter`, the default where available).** AirTouch uses GNOME's own
input-injection interface, which needs no setup and no root. While it runs,
GNOME shows its orange screen-sharing mark in the top bar. That is how AirTouch
is allowed to move the pointer; nothing on the screen is recorded. Clicking the
mark, or locking the screen, stops AirTouch.

**Virtual devices (`uinput`).** Elsewhere AirTouch creates a virtual
touchscreen and pointer through `/dev/uinput`, which is root-only by default.
Install the bundled rule once (it lets programs in your desktop session inject
input, the same permission Steam's controller support uses):

    sudo install -m 0644 udev/70-airtouch-uinput.rules /etc/udev/rules.d/
    sudo udevadm control --reload
    sudo udevadm trigger /sys/devices/virtual/misc/uinput

## How it works

Each camera frame goes through MediaPipe's hand and face landmarkers. Everything
after that is plain Python with no I/O, which is what the tests exercise.

| Module | Role |
| --- | --- |
| `camera.py` | Opens and reads the webcam, and says which other program has it when it will not open. |
| `tracker.py`, `face.py` | MediaPipe hand and face landmarkers. |
| `gesture.py` | Hand landmarks to touch events: pinch detection with hysteresis and debounce, One Euro smoothing, tap versus drag. |
| `features.py` | Face landmarks to per-frame gaze measurements: iris offsets, head pose, blink rejection. |
| `gaze_model.py` | Measurements to a point on the screen. A geometric model fitted with six numbers per user, with plain regressions as fallbacks chosen by held-out error. |
| `calibration.py`, `calibrate.py` | The calibration procedure, and its screen and saved file. |
| `gaze_pointer.py` | Noisy gaze points to calm pointer moves: jump on a clear landing, sharpen briefly, then stay silent. |
| `control.py` | Runs both inputs per frame and decides who moves the pointer. |
| `mutter.py`, `uinput.py` | The two ways of injecting input. |
| `app.py`, `__main__.py` | The run loop, the self-check and the command line. |

## Tests

    uv run python -m unittest discover -s tests

The gaze tests run against a simulated user (`tests/gaze_sim.py`), so no camera
is needed.

## Known limits

- One hand, one contact: no multi-touch gestures.
- Eyes-only mode can move the pointer but cannot click.
- The gaze model assumes the camera is at the top centre of the screen it
  drives, which on GNOME is the built-in panel.
- With the `uinput` backend and an external monitor attached, the hover pointer
  spans all screens.
- The GNOME backend speaks Mutter's private interface as of GNOME 51, and the
  `uinput` backend is written for x86-64.

## What's next

See [TODO.md](TODO.md) for upcoming features, with accessibility first, and
[ACCESSIBILITY.md](ACCESSIBILITY.md) for notes on the ISO standards that apply.

## Credits

The models in `models/` are MediaPipe's hand and face landmarkers, and the
photo and landmark data in `tests/fixtures/` come from MediaPipe's public
sample assets.
