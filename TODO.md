# Upcoming features

Proposed work. Start with "Resume here", which records where testing stopped.
After that the accessibility group is the priority; the rest is roughly in
order of usefulness within each group. None of the features is started.

## Resume here: hand touch does not work yet on this laptop

Where testing stopped on 5 December 2026. AirTouch was run in hand-only mode
(`uv run airtouch --mode touch --preview`) and did not give a usable
touchscreen.

What was found:

- The self-check passes: both models load, the camera delivers 1280x720, the
  face is seen, and input through GNOME works with no setup. There is no eye
  calibration yet.
- Hand tracking, pinch detection and delivery of touch events to GNOME all
  work mechanically. What the desktop then does with a delivered touch has
  not been confirmed.
- **The hand is held lower than the mapped region.** In the one clear attempt
  the hand was at 31-48% across and 68-76% down the mirrored camera view. The
  default region ends at 65% down, so the pinch was detected but the touch
  landed on the bottom edge of the screen.
- **A resting hand is taken for input.** A hand lying still at 13-25% across
  and 83-94% down, probably on the keyboard or touchpad, sent the pointer to
  the bottom-left corner. Its thumb and index finger sit close enough together
  (a pinch value of 0.22-0.28 against a threshold of 0.25) to cause a stray
  touch there.
- **The frame rate is low**, 11-16 frames a second. The camera alone delivers
  only 15-19, even at 640x360, which points to a long exposure in the room's
  light. Hand tracking takes 40-57 ms a frame on top. A smaller picture does
  not help.
- Eye tracking was not tested at all, on screen or off, because it needs a
  calibration first.

What to do next:

- [ ] Decide whether a hand outside the mapped region should be ignored
      instead of being pinned to the nearest edge (`airtouch/gesture.py`).
      Without this, a resting hand keeps dragging the pointer into the corner
      whatever the region is. This was proposed and is awaiting a decision.
- [ ] Try the region moved down: `--box 0.2,0.35,0.8,0.8`. It is based on a
      single attempt, so adjust it from more of them.
- [ ] Learn the region from where the user actually holds their hand, as part
      of calibration, so that it is not a fixed default.
- [ ] Confirm that a delivered touch really acts on the desktop: pinch on a
      button and see it pressed.
- [ ] Test again with more light on the hand and see whether the frame rate
      rises.
- [ ] Run `uv run airtouch --calibrate`, then test the eyes, including gaze
      that falls off the screen.

How it was measured: the same pipeline as the app, with a line printed every
two seconds giving the frame rate, the hand's place in the camera view, the
range of the pinch value, and the events sent.

## Accessibility

These come first. Together they are what would let someone use the desktop
without a hand on the keyboard or touchpad. The ISO standards that apply, with
links, are in [ACCESSIBILITY.md](ACCESSIBILITY.md).

### Two ways to set up

- [ ] An explicit setup tutorial: a guided first run that teaches each gesture
      and each step of speaking a command, and calibrates as it goes. By the
      end it has the gaze calibration, the user's long-blink duration and
      their default configuration.
- [ ] As the alternative, a quick settings menu: the user chooses their
      settings directly, and the calibration follows from those choices,
      covering only what they need.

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

### Speaking a command to Claude, hands-free

The first thing to make work with the gestures above. The problem to solve is
the whole progression: spacebar held to open the mic, then speech to text, then
send. Holding the key is only the first step.

- [ ] Treat the progression as states: waiting, mic open, text ready, sent.
      Within each state the user must be able to carry out the next step with
      a gesture, so that nothing depends on a single way of doing it.
- [ ] Spoken commands while the mic is open. The user can say a command to
      close the mic, to send the command and continue, or to keep the mic open
      until a long blink.
- [ ] The default configuration: a long blink opens the mic, and it stays open
      while the user speaks the whole command or prompt, whether or not they
      open their eyes. A second long blink sends it.
- [ ] Other configurations to choose from, such as the mic closing when the
      user opens their eyes.
- [ ] Select each user's default configuration at calibration, according to
      their input during it.
- [ ] Work out the hand-off between steps: what opens the mic, where spoken
      commands are recognised in the flow, and what sends the finished text.
- [ ] Keep it simple: the spacebar is the one key used for Claude commands.
- [ ] During a long blink the user's eyes are closed, so they cannot see what
      happens on screen. Play a beep when Claude is responding, so that it is
      not missed. To be worked out: how AirTouch learns that Claude is
      responding.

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
