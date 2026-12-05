# Upcoming features

Proposed work. The accessibility group is the priority; the rest is roughly in
order of usefulness within each group. Nothing here is started.

## Accessibility

These two come first. Together they are what would let someone use the desktop
without a hand on the keyboard or touchpad.

### Calibration that is quick to start and keeps getting better

- [ ] Research first, intensively: survey the published work on few-point,
      single-point and implicit gaze calibration, and measure every candidate
      against the simulated user in `tests/gaze_sim.py` and against real
      sessions before choosing defaults.
- [ ] One-shot calibration at several durations: a single pass offered in
      different lengths, from one dot for a few seconds, through today's nine
      dots in half a minute, to a longer and more thorough pass. Each reports
      the typical miss it achieved, so the trade between time spent and
      precision is visible.
- [ ] Continuous precision learning: keep refining the model during normal
      use, from the moments that reveal where the user was really looking,
      such as a pinch landing on a target or a correction made straight after
      a gaze jump. Precision should improve with use and drift should be
      corrected without ever asking for a recalibration.
- [ ] Safeguards for the above: learn only from evidence that agrees with
      itself, never let precision get worse than the last explicit
      calibration, and offer a way to reset what was learned.

### Customizable gestures

- [ ] Let the user map gestures to actions in a config file. Gestures include
      a long blink, a wink and the different pinches; actions include a click,
      a key press and holding a key down.
- [ ] The first example to make work: a long blink holds the spacebar, as
      push-to-talk for speaking a command to Claude.
- [ ] The default: a long blink opens the mic, and it stays open while the
      user speaks the whole command or prompt, whether or not they open their
      eyes. A second long blink sends it.
- [ ] As a setting instead of the default: the hold ends when the user opens
      their eyes, or says "close mic".
- [ ] The real problem to solve is the whole progression, hands-free:
      spacebar held to open the mic, then speech to text, then send. Holding
      the key is only the first step. Work out each step and the hand-off to
      the next: what opens the mic, where "close mic" is recognised in that
      flow, and what sends the finished text.
- [ ] Define a long blink as the eyes staying closed for longer than a set
      duration. That duration is either a setting the user chooses, or a
      variable recorded at calibration: the longest blink the user made while
      not speaking. Anything longer than their longest ordinary blink is then
      deliberate.
- [ ] Record that variable during calibration and save it with the rest of
      the calibration.
- [ ] Keyboard injection in both backends, which today send only pointer and
      touch events.
- [ ] Blink and wink detection as events. The eyelid opening is already
      measured, but only to discard frames in which the iris cannot be placed.

## Gestures

- [ ] Clicking in eyes-only mode, for example by dwelling on a spot.
- [ ] Look and pinch: an option for a pinch to touch where the eyes rest,
      instead of where the hand points.
- [ ] Right click and long press, for example a thumb to middle finger pinch.
- [ ] Two hands and multi-touch: pinch to zoom, two-finger scroll.

## Eyes

- [ ] Named calibration profiles, for different seats, glasses or users.
- [ ] Cameras that are not at the top centre of the screen, such as an
      external webcam.
- [ ] Gaze on external monitors.

## Desktop integration

- [ ] A config file, so tuning flags need not be repeated on every run.
- [ ] Run in the background: a systemd user service, with a hotkey or tray
      icon to pause and resume.
- [ ] A `--monitor` option to choose which screen to drive.
- [ ] Wayland desktops other than GNOME, through the desktop portal's remote
      desktop interface.
- [ ] `uinput` backend: keep the hover pointer on one monitor.
- [ ] `uinput` backend: architectures other than x86-64.

## Project

- [ ] Choose a license and add a `LICENSE` file.
- [ ] Run outside a checkout: the models are found relative to the source
      tree, so an installed package cannot find them. Fetch them on first run
      or ship them inside the package.
- [ ] Continuous integration that runs the unit tests on every push.
- [ ] A `.gitignore`.
