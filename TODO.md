# Upcoming features

Proposed work, roughly in order of usefulness within each group. Nothing here
is started.

## Gestures

- [ ] Clicking in eyes-only mode, for example by dwelling on a spot.
- [ ] Look and pinch: an option for a pinch to touch where the eyes rest,
      instead of where the hand points.
- [ ] Right click and long press, for example a thumb to middle finger pinch.
- [ ] Two hands and multi-touch: pinch to zoom, two-finger scroll.

## Eyes

- [ ] Quick recalibration that corrects drift from one or two dots, without
      redoing all nine.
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
