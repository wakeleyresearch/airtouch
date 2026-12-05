"""A simulated user in front of the laptop, for testing gaze estimation without
a camera. numpy only.

A head with two eyeballs looks at points on the screen; the eye corners and the
iris centres are projected into a 1280x720 camera image, and from those the
quantities of `GazeSample` are computed and made noisy. The simulated person
also behaves like one: the head partly follows the eyes, sways, blinks, takes a
moment to glance at a new target, and sits differently from one session to the
next.

Geometry is in the camera frame (see gaze_model): x toward image right, y
toward image bottom, z out of the camera toward the user, in cm.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from airtouch.features import GazeSample
from airtouch.gaze_model import CAMERA_ABOVE_CM

if TYPE_CHECKING:
    from calibration import CalibrationSession

SCREEN_CM = (30.2, 18.9)
IMAGE_PX = (1280, 720)
FOCAL_PX = 900.0  # about 71 degrees of horizontal field of view
FPS = 30.0

# From the neck pivot to the midpoint between the eyes, in the head's own frame
# (x toward image right, y toward the chin, z toward the back of the head).
_NECK_TO_EYES = np.array([0.0, -10.0, -8.0])


@dataclass(frozen=True)
class User:
    """One person's anatomy and habits, and how the tracker mis-measures them."""

    ipd: float = 6.3  # cm between the eyeball centres
    eye_radius: float = 1.2  # cm from the eye's centre of rotation to the iris centre
    eye_width: float = 3.0  # cm from corner to corner
    inner_depth: float = 0.7  # cm the inner eye corner sits in front of the eyeball centre
    outer_depth: float = 0.4
    canthal_drop: float = 0.15  # cm the inner corner sits below the outer one
    kappa_h: float = math.radians(5.0)  # the optical axis points this far outward of the line of sight
    kappa_v: float = math.radians(1.5)  # and this far below it
    follow_yaw: float = 0.25  # share of a gaze shift that the head takes over
    follow_pitch: float = 0.2
    eye_y_gain: float = 0.8  # eyelids hide part of the iris, so vertical offsets read low
    lid_gain: float = 0.25  # openness lost per radian of downward eye rotation
    openness: float = 0.3  # eyelid opening / eye width when looking straight ahead
    pose_bias: tuple[float, float] = (0.0, 0.0)  # tracker artefact: eye offset per radian of head yaw, pitch
    angle_gain: float = 1.0  # the tracker reports head angles times this
    position_scale: float = 1.0  # and head positions times this
    origin: tuple[float, float, float] = (0.0, 2.0, 5.0)  # the tracker's head origin, from the eye midpoint, head frame


def random_user(rng: np.random.Generator) -> User:
    """A person drawn from the spread of anatomy, habits and tracker artefacts
    that the experiments cover."""
    return User(
        ipd=rng.uniform(5.8, 6.8),
        eye_radius=rng.uniform(1.05, 1.3),
        eye_width=rng.uniform(2.7, 3.3),
        inner_depth=rng.uniform(0.4, 1.0),
        outer_depth=rng.uniform(0.1, 0.7),
        canthal_drop=rng.uniform(0.0, 0.3),
        kappa_h=math.radians(rng.uniform(2.0, 7.0)),
        kappa_v=math.radians(rng.uniform(-1.0, 3.0)),
        follow_yaw=rng.uniform(0.05, 0.5),
        follow_pitch=rng.uniform(0.05, 0.4),
        eye_y_gain=rng.uniform(0.6, 1.0),
        lid_gain=rng.uniform(0.15, 0.35),
        openness=rng.uniform(0.25, 0.35),
        pose_bias=(rng.normal(0.0, 0.06), rng.normal(0.0, 0.06)),
        angle_gain=rng.uniform(0.85, 1.15),
        position_scale=rng.uniform(0.9, 1.1),
        origin=(0.0, rng.uniform(0.0, 4.0), rng.uniform(2.0, 8.0)),
    )


@dataclass(frozen=True)
class Posture:
    """How the user sits: where the midpoint between the eyes is, and the
    head's resting yaw, pitch and roll. The defaults are a laptop on a desk
    with its screen tilted back: the face is a little above the camera's axis
    and seen slightly from below."""

    position: tuple[float, float, float] = (0.0, -5.0, 55.0)
    angles: tuple[float, float, float] = (0.0, math.radians(-8.0), 0.0)


def random_posture(rng: np.random.Generator) -> Posture:
    """A way of sitting at the laptop: 45 to 65 cm away, the head a few cm and
    a few degrees off the default."""
    return Posture(
        position=(rng.normal(0.0, 2.5), rng.normal(-5.0, 3.0), rng.uniform(45.0, 65.0)),
        angles=(
            math.radians(rng.normal(0.0, 4.0)),
            math.radians(rng.normal(-8.0, 5.0)),
            math.radians(rng.normal(0.0, 3.0)),
        ),
    )


def shifted(posture: Posture, rng: np.random.Generator, scale: float = 1.0) -> Posture:
    """The same person after settling into a different position: a few cm and
    several degrees away."""
    move = rng.normal(0.0, [3.0, 2.0, 4.0]) * scale
    turn = np.radians(rng.normal(0.0, [5.0, 4.0, 3.0])) * scale
    x, y, z = np.array(posture.position) + move
    return Posture(
        position=(float(x), float(y), float(max(z, 35.0))),
        angles=tuple(float(a) for a in np.array(posture.angles) + turn),
    )


@dataclass(frozen=True)
class Noise:
    """Per-frame standard deviations of the tracker's measurements."""

    eye: float = 0.006  # eye widths, on eye_x and eye_y
    angle: float = math.radians(0.8)  # on yaw, pitch and roll
    position: float = 0.4  # cm, on x, y and z
    # Share of the variance that wanders slowly (time constant 0.5 s) instead
    # of being independent from frame to frame. Averaging does not remove it.
    slow: float = 0.5

    @staticmethod
    def level(q: float, slow: float = 0.5) -> Noise:
        """From the best case the tracker might deliver (q = 0) to the worst
        (q = 1), spaced evenly in the logarithm."""
        return Noise(
            eye=0.002 * 10.0**q,
            angle=math.radians(0.3) * (2.0 / 0.3) ** q,
            position=0.2 * 5.0**q,
            slow=slow,
        )


NO_NOISE = Noise(eye=0.0, angle=0.0, position=0.0)


@dataclass
class Trace:
    """Simulated frames. `fields` holds the GazeSample fields, one row per
    frame, and `clean` the same before measurement noise; `gaze` is where the
    eyes really pointed, `target` the point the user was asked to look at,
    `group` the index of that target."""

    t: np.ndarray
    fields: np.ndarray
    clean: np.ndarray
    gaze: np.ndarray
    target: np.ndarray
    group: np.ndarray

    def samples(self) -> list[GazeSample]:
        """The frames as the tracker would hand them over."""
        return [GazeSample(*row[:9], valid=bool(row[9])) for row in self.fields.tolist()]


def rotation(yaw: np.ndarray, pitch: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """Head-to-camera rotation matrices: roll, then pitch, then yaw, with the
    signs of GazeSample. A head at zero angles faces the camera."""
    yaw, pitch, roll = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (yaw, pitch, roll)))
    zero, one = np.zeros_like(yaw), np.ones_like(yaw)

    def matrix(rows: list[list[np.ndarray]]) -> np.ndarray:
        return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)

    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    turn = matrix([[cy, zero, -sy], [zero, one, zero], [sy, zero, cy]])
    nod = matrix([[one, zero, zero], [zero, cp, -sp], [zero, sp, cp]])
    tilt = matrix([[cr, -sr, zero], [sr, cr, zero], [zero, zero, one]])
    return turn @ nod @ tilt


def screen_point(points: np.ndarray) -> np.ndarray:
    """Screen fractions to camera-frame positions."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return np.stack(
        [
            -(points[:, 0] - 0.5) * SCREEN_CM[0],
            CAMERA_ABOVE_CM + points[:, 1] * SCREEN_CM[1],
            np.zeros(len(points)),
        ],
        axis=1,
    )


def _project(points: np.ndarray) -> np.ndarray:
    """Camera-frame positions to image pixels."""
    return np.stack(
        [
            FOCAL_PX * points[:, 0] / points[:, 2] + IMAGE_PX[0] / 2,
            FOCAL_PX * points[:, 1] / points[:, 2] + IMAGE_PX[1] / 2,
        ],
        axis=1,
    )


def _wander(n: int, channels: int, tau_s: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance noise that drifts with the given time constant."""
    keep = math.exp(-1.0 / (tau_s * FPS))
    drive = rng.normal(0.0, math.sqrt(1.0 - keep * keep), (n, channels))
    out = np.empty((n, channels))
    state = rng.normal(0.0, 1.0, channels)
    for i in range(n):
        state = keep * state + drive[i]
        out[i] = state
    return out


def observe(
    user: User,
    gaze: np.ndarray,
    eyes: np.ndarray,
    angles: np.ndarray,
    closure: np.ndarray,
    noise: Noise,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """What the tracker reports for consecutive frames, as rows of GazeSample
    fields, and the same without measurement noise. `gaze` are the screen
    fractions looked at, `eyes` the midpoint between the eyes, `angles` the
    head's yaw, pitch and roll, `closure` how far a blink has shut the eyes
    (0 open, 1 shut)."""
    n = len(gaze)
    head = rotation(angles[:, 0], angles[:, 1], angles[:, 2])
    looked_at = screen_point(gaze)
    eye_x, eye_y, lowered = np.zeros(n), np.zeros(n), np.zeros(n)
    for side in (1.0, -1.0):  # +1: the eye toward image right, the user's left eye
        centre = np.array([side * user.ipd / 2, 0.0, 0.0])
        inner = centre + [-side * user.eye_width / 2, user.canthal_drop / 2, -user.inner_depth]
        outer = centre + [side * user.eye_width / 2, -user.canthal_drop / 2, -user.outer_depth]
        eyeball = eyes + head @ centre
        sight = looked_at - eyeball
        sight /= np.linalg.norm(sight, axis=1, keepdims=True)
        sight_in_head = np.einsum("nji,nj->ni", head, sight)
        optical = np.einsum(
            "ij,nj->ni", rotation(side * user.kappa_h, user.kappa_v, 0.0), sight_in_head
        )
        iris = _project(eyeball + user.eye_radius * np.einsum("nij,nj->ni", head, optical))
        left, right = (inner, outer) if side > 0 else (outer, inner)
        left, right = _project(eyes + head @ left), _project(eyes + head @ right)
        axis = right - left
        width = np.linalg.norm(axis, axis=1)
        axis /= width[:, None]
        offset = iris - (left + right) / 2
        eye_x += 0.5 * np.einsum("ni,ni->n", offset, axis) / width
        eye_y += 0.5 * (offset[:, 1] * axis[:, 0] - offset[:, 0] * axis[:, 1]) / width
        lowered += 0.5 * np.arcsin(np.clip(sight_in_head[:, 1], -1.0, 1.0))

    eye_x = eye_x + user.pose_bias[0] * angles[:, 0]
    # A closing lid drags the visible part of the iris down with it.
    eye_y = user.eye_y_gain * eye_y + user.pose_bias[1] * angles[:, 1] + 0.08 * closure
    openness = (user.openness - user.lid_gain * lowered) * (1.0 - closure)
    origin = (eyes + head @ np.array(user.origin)) * user.position_scale
    clean = np.column_stack([eye_x, eye_y, angles * user.angle_gain, origin, openness])

    sigma = np.array([noise.eye] * 2 + [noise.angle] * 3 + [noise.position] * 3 + [0.01])
    jitter = math.sqrt(1.0 - noise.slow) * rng.normal(0.0, 1.0, (n, 9))
    jitter += math.sqrt(noise.slow) * _wander(n, 9, 0.5, rng)
    valid = closure < 0.4
    return np.column_stack([clean + sigma * jitter, valid]), np.column_stack([clean, valid])


def _blinks(n: int, rng: np.random.Generator, per_second: float = 0.25) -> np.ndarray:
    """Eye closure per frame: blinks about every four seconds, 0.2 to 0.4 s long."""
    closure = np.zeros(n)
    i = int(rng.exponential(FPS / per_second))
    while i < n:
        shut = int(rng.integers(2, 7))
        profile = np.concatenate([[0.3, 0.8], np.ones(shut), [0.8, 0.5, 0.2]])
        closure[i : i + len(profile)] = profile[: n - i]
        i += len(profile) + int(rng.exponential(FPS / per_second))
    return closure


def look_at(
    user: User,
    posture: Posture,
    targets: Sequence[tuple[float, float]],
    dwell_s: float,
    noise: Noise,
    rng: np.random.Generator,
    head_motion: float = 0.0,
    sway: float = 1.0,
    blinks: bool = True,
) -> Trace:
    """The user looks at each target in turn for `dwell_s` seconds.

    The eyes reach a new target after a reaction time, in a saccade that often
    falls short and is corrected a moment later; the head follows part of the
    way and never holds quite still (`sway` scales that). `head_motion` makes
    the user also turn and nod the head slowly throughout, as a calibration may
    ask them to: 1.0 is about 8 degrees each way of turning and 5 of nodding.
    """
    targets = np.asarray(targets, dtype=float).reshape(-1, 2)
    per = round(dwell_s * FPS)
    n = per * len(targets)
    t = np.arange(n) / FPS
    group = np.repeat(np.arange(len(targets)), per)

    # Where the eyes point, frame by frame.
    gaze = np.empty((n, 2))
    resting = rng.uniform(0.1, 0.9, 2)
    aim = np.empty((n, 2))  # where the head is heading
    distance = posture.position[2]
    for k, target in enumerate(targets):
        final = target + rng.normal(0.0, 0.4, 2) / np.array(SCREEN_CM) * distance / 55.0
        short = final + (resting - final) * abs(rng.normal(0.08, 0.06))
        react = min(int(rng.uniform(0.18, 0.35) * FPS), per - 1)
        correct = min(react + 1 + int(rng.uniform(0.13, 0.25) * FPS), per)
        frames = slice(k * per, (k + 1) * per)
        segment = np.tile(final, (per, 1))
        segment[:react] = resting
        segment[react] = (resting + short) / 2  # caught mid-flight
        segment[react + 1 : correct] = short
        gaze[frames] = segment
        aim[frames] = final
        aim[k * per : k * per + react] = resting
        resting = final

    # Head pose: follows the eyes part of the way, with a lag, and sways.
    rest = np.array(posture.angles)
    centre = screen_point(np.array([[0.5, 0.5]]))[0]
    eccentric = np.arctan((screen_point(aim) - centre)[:, :2] / distance)
    stance = np.repeat(np.radians(rng.normal(0.0, [1.0, 0.7, 0.5], (len(targets), 3))), per, axis=0)
    wanted = rest + stance
    wanted[:, 0] += user.follow_yaw * eccentric[:, 0]
    wanted[:, 1] += user.follow_pitch * eccentric[:, 1]
    angles = np.empty((n, 3))
    state = wanted[0]
    blend = 1.0 - math.exp(-1.0 / (0.25 * FPS))
    for i in range(n):
        state = state + blend * (wanted[i] - state)
        angles[i] = state
    angles += sway * np.radians(0.4) * _wander(n, 3, 2.0, rng)
    for axis, (low, high) in enumerate([(6.0, 10.0), (4.0, 7.0)]):
        period = rng.uniform(1.7, 3.2)
        angles[:, axis] += head_motion * math.radians(rng.uniform(low, high)) * np.sin(
            2 * math.pi * (t / period + rng.uniform())
        )

    pivot = np.array(posture.position) - rotation(*rest) @ _NECK_TO_EYES
    eyes = pivot + rotation(angles[:, 0], angles[:, 1], angles[:, 2]) @ _NECK_TO_EYES
    eyes = eyes + sway * 0.2 * _wander(n, 3, 2.0, rng)

    closure = _blinks(n, rng) if blinks else np.zeros(n)
    fields, clean = observe(user, gaze, eyes, angles, closure, noise, rng)
    return Trace(
        t=t, fields=fields, clean=clean, gaze=gaze, target=np.repeat(targets, per, axis=0), group=group
    )


def grid(columns: int, rows: int, margin: float = 0.08) -> list[tuple[float, float]]:
    """Calibration targets on a regular grid, kept `margin` in from the edges."""
    return [
        (float(u), float(v))
        for v in np.linspace(margin, 1.0 - margin, rows)
        for u in np.linspace(margin, 1.0 - margin, columns)
    ]


def layout(count: int, margin: float = 0.08) -> list[tuple[float, float]]:
    """The calibration layouts compared in the experiments: 5 (corners and
    centre), 9 (3x3), 13 (3x3 plus the centres of its four cells) and 16 (4x4)."""
    low, high = margin, 1.0 - margin
    quarter, three_quarters = (low + 0.5) / 2, (high + 0.5) / 2
    corners = [(low, low), (high, low), (low, high), (high, high)]
    inner = [
        (quarter, quarter),
        (three_quarters, quarter),
        (quarter, three_quarters),
        (three_quarters, three_quarters),
    ]
    if count == 5:
        return [(0.5, 0.5)] + corners
    if count == 9:
        return grid(3, 3, margin)
    if count == 13:
        return grid(3, 3, margin) + inner
    if count == 16:
        return grid(4, 4, margin)
    raise ValueError(f"no layout with {count} targets")


def follow_prompts(
    session: CalibrationSession,
    user: User,
    posture: Posture,
    noise: Noise,
    rng: np.random.Generator,
    head_motion: float = 0.0,
    patience_s: float = 8.0,
) -> float:
    """The simulated user goes through a calibration: they look at whichever
    dot `session.update` asks for until it moves on. Returns how many seconds
    that took."""
    t = 0.0
    prompt = session.update(None, t)
    previous = None
    while not prompt.finished:
        target = prompt.target
        seen = [target] if previous is None else [previous, target]
        trace = look_at(user, posture, seen, patience_s, noise, rng, head_motion=head_motion)
        for sample in trace.samples()[-round(patience_s * FPS) :]:
            t += 1.0 / FPS
            prompt = session.update(sample, t)
            if prompt.finished or prompt.target != target:
                break
        else:
            raise RuntimeError("the session stayed on one target")
        previous = target
    return t
