"""Maps per-frame eye and head measurements to a point on the screen. Pure logic.

A calibration shows the user known screen points; `fit_gaze_model` turns the
samples collected there into a `GazeModel`.

The main estimator is geometric. The iris offset between the eye corners says
how far the gaze is turned away from the line between the eye and the camera,
once it is corrected for how far the face is turned away from that line; the
gaze ray is then followed from the head's position to the screen. Only six
numbers are fitted per user, so a short calibration is enough and the result
survives the user moving. Because it rests on assumptions about what the
tracker reports, plain regressions are fitted as well, and one of them replaces
it when it predicts held-out calibration targets clearly better.

The fit is an ordinary regression of gaze direction on those measurements. Its
known side effect is wanted here: the noisier the iris offsets, the more the
predictions are pulled toward the middle of the screen, which is the best
guess when the measurement says little. (Fitting the other way round and
inverting removes that pull, but then amplifies the noise instead; in
simulation the pointer ended up no closer to the gaze.)

Geometry is in the camera frame: x toward image right (the user's left), y
toward image bottom, z out of the camera toward the user, in cm. The camera
sits at the top centre of the screen plane z = 0.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from .features import GazeSample

# The camera lens sits about this far above the top edge of the picture, in cm.
CAMERA_ABOVE_CM = 0.7

# Feature scales, so that one ridge strength suits every feature: eye offsets
# in eye widths, angles in radians.
_EYE, _ANGLE = 0.1, 0.2
# Columns of the measurement matrix.
_EX, _EY, _YAW, _PITCH, _ROLL, _X, _Y, _Z = range(8)

# Samples further than this many median distances from the centre of their
# calibration target are dropped (about 3.5 standard deviations).
_OUTLIER = 3.0
_MIN_TARGETS = 4
_MIN_SAMPLES_PER_TARGET = 5
# Another estimator replaces the geometric one only if its miss on held-out
# targets is lower by more than this share. Picking the lowest outright is
# worse: on a still-headed calibration a regression can look a little better
# and then fail as soon as the user moves.
_SWITCH_MARGIN = 0.15
# Frames averaged to measure the scatter that quick averaging does not remove:
# a third of a second at 30 frames per second.
_WANDER_FRAMES = 10


def _measurements(samples: Sequence[GazeSample]) -> np.ndarray:
    return np.array(
        [(s.eye_x, s.eye_y, s.yaw, s.pitch, s.roll, s.x, s.y, s.z) for s in samples],
        dtype=float,
    ).reshape(-1, 8)


def _derolled(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eye offsets turned from the eyes' own axes into image axes."""
    c, s = np.cos(m[:, _ROLL]), np.sin(m[:, _ROLL])
    return m[:, _EX] * c - m[:, _EY] * s, m[:, _EX] * s + m[:, _EY] * c


def _camera_line(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per sample: the unit vector from the head to the camera, and two unit
    vectors across it that line up with the image's x and y axes."""
    toward = -m[:, _X : _Z + 1] / np.linalg.norm(m[:, _X : _Z + 1], axis=1, keepdims=True)
    across_x = np.array([1.0, 0.0, 0.0]) - toward[:, :1] * toward
    across_x /= np.linalg.norm(across_x, axis=1, keepdims=True)
    return toward, across_x, np.cross(across_x, toward)


def _ray_features(m: np.ndarray) -> np.ndarray:
    """What the gaze direction depends on, seen from the camera: the iris
    offsets, and how far the face is turned away from the camera."""
    ex, ey = _derolled(m)
    _, across_x, across_y = _camera_line(m)
    cos_pitch = np.cos(m[:, _PITCH])
    facing = np.stack(
        [np.sin(m[:, _YAW]) * cos_pitch, np.sin(m[:, _PITCH]), -np.cos(m[:, _YAW]) * cos_pitch],
        axis=1,
    )
    return np.stack(
        [
            np.ones(len(m)),
            ex / _EYE,
            ey / _EYE,
            np.einsum("ij,ij->i", facing, across_x) / _ANGLE,
            np.einsum("ij,ij->i", facing, across_y) / _ANGLE,
        ],
        axis=1,
    )


def _direct_features(m: np.ndarray, terms: Sequence[str]) -> np.ndarray:
    columns = {
        "ex": m[:, _EX] / _EYE,
        "ey": m[:, _EY] / _EYE,
        "yaw": m[:, _YAW] / _ANGLE,
        "pitch": m[:, _PITCH] / _ANGLE,
        "roll": m[:, _ROLL] / _ANGLE,
    }
    return np.stack([np.ones(len(m))] + [columns[term] for term in terms], axis=1)


def _screen_cm(points: np.ndarray, size_cm: tuple[float, float]) -> np.ndarray:
    """Screen fractions to positions in the camera frame."""
    return np.stack(
        [
            -(points[:, 0] - 0.5) * size_cm[0],
            CAMERA_ABOVE_CM + points[:, 1] * size_cm[1],
            np.zeros(len(points)),
        ],
        axis=1,
    )


def _ray_targets(m: np.ndarray, points: np.ndarray, size_cm: tuple[float, float]) -> np.ndarray:
    """The gaze direction that looking at `points` requires, as its two
    components across the line from the head to the camera."""
    gaze = _screen_cm(points, size_cm) - m[:, _X : _Z + 1]
    gaze /= np.linalg.norm(gaze, axis=1, keepdims=True)
    _, across_x, across_y = _camera_line(m)
    return np.stack(
        [np.einsum("ij,ij->i", gaze, across_x), np.einsum("ij,ij->i", gaze, across_y)], axis=1
    )


def _ray_points(m: np.ndarray, across: np.ndarray, size_cm: tuple[float, float]) -> np.ndarray:
    """Where a gaze ray with the given components across the camera line meets
    the screen, as screen fractions."""
    toward, across_x, across_y = _camera_line(m)
    along = np.sqrt(1.0 - np.minimum(np.sum(across**2, axis=1), 0.8))
    gaze = across[:, :1] * across_x + across[:, 1:] * across_y + along[:, None] * toward
    # A ray that does not head for the screen plane is held just short of parallel to it.
    reach = -m[:, _Z] / np.minimum(gaze[:, 2], -0.1)
    hit = m[:, _X : _Z + 1] + reach[:, None] * gaze
    return np.stack(
        [0.5 - hit[:, 0] / size_cm[0], (hit[:, 1] - CAMERA_ABOVE_CM) / size_cm[1]], axis=1
    )


@dataclass(frozen=True)
class _Estimator:
    """A way to predict the gaze point: an optional geometric ray stage, plus
    an optional regression straight to screen fractions (on its own, or as a
    correction to the ray stage)."""

    ray: bool = False
    terms: tuple[str, ...] = ()
    ridge: float = 0.0


# Expected ray coefficients before seeing data, from anatomy: the iris sits
# about 1.2 cm from the eye's centre of rotation and an eye is about 3 cm wide,
# so a gaze component is about 2.5 eye widths of iris offset; the eye corners
# sit about 0.5 cm in front of that centre, so turning the face away from the
# camera shifts the iris between them by about 0.4 of the turn.
_GAIN, _CORNER = 2.5 * _EYE, 0.4 * _ANGLE
# How firmly the head-turn terms are held to anatomy: enough that a calibration
# with a still head cannot talk them into nonsense, while one with head
# movement can still correct them.
_HEAD_RIDGE = 0.1

# In order of preference. The first is used unless a later one is clearly better.
ESTIMATORS: dict[str, _Estimator] = {
    "ray": _Estimator(ray=True),
    "ray+fit": _Estimator(ray=True, terms=("ex", "ey", "yaw", "pitch", "roll"), ridge=1e-2),
    "eye+head": _Estimator(terms=("ex", "ey", "yaw", "pitch", "roll"), ridge=1e-3),
    "eye": _Estimator(terms=("ex", "ey"), ridge=1e-4),
}


@dataclass
class _Fit:
    ray_coef: np.ndarray | None
    direct_coef: np.ndarray | None


def _ridge(phi: np.ndarray, y: np.ndarray, penalty: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Least squares for one output, with each coefficient pulled toward its prior."""
    n = len(phi)
    return np.linalg.solve(
        phi.T @ phi + n * np.diag(penalty), phi.T @ y + n * penalty * prior
    )


def _fit_ray(m: np.ndarray, points: np.ndarray, size_cm: tuple[float, float]) -> np.ndarray:
    """Coefficients that turn ray features into the gaze direction's two
    components across the camera line. Each component is fitted from the iris
    offset and the face turn along the same axis."""
    features = _ray_features(m)
    wanted = _ray_targets(m, points, size_cm)
    coef = np.zeros((features.shape[1], 2))
    for axis in range(2):
        used = [0, 1 + axis, 3 + axis]
        coef[used, axis] = _ridge(
            features[:, used],
            wanted[:, axis],
            penalty=np.array([0.0, 1e-6, _HEAD_RIDGE]),
            prior=np.array([0.0, _GAIN, _CORNER]),
        )
    return coef


def _fit(
    spec: _Estimator, m: np.ndarray, points: np.ndarray, size_cm: tuple[float, float]
) -> _Fit:
    ray_coef = direct_coef = None
    base = np.zeros_like(points)
    if spec.ray:
        ray_coef = _fit_ray(m, points, size_cm)
        base = _ray_points(m, _ray_features(m) @ ray_coef, size_cm)
    if spec.terms:
        phi = _direct_features(m, spec.terms)
        penalty = np.full(phi.shape[1], spec.ridge)
        penalty[0] = 0.0
        direct_coef = np.stack(
            [_ridge(phi, (points - base)[:, k], penalty, np.zeros_like(penalty)) for k in range(2)],
            axis=1,
        )
    return _Fit(ray_coef, direct_coef)


def _predict(
    fit: _Fit, terms: Sequence[str], m: np.ndarray, size_cm: tuple[float, float]
) -> np.ndarray:
    points = np.zeros((len(m), 2))
    if fit.ray_coef is not None:
        points = _ray_points(m, _ray_features(m) @ fit.ray_coef, size_cm)
    if fit.direct_coef is not None:
        points = points + _direct_features(m, terms) @ fit.direct_coef
    return points


def _distances(delta: np.ndarray, size_cm: tuple[float, float]) -> np.ndarray:
    """Lengths of screen-fraction offsets, as fractions of the screen diagonal."""
    return np.hypot(delta[:, 0] * size_cm[0], delta[:, 1] * size_cm[1]) / math.hypot(*size_cm)


def _inliers(
    m: np.ndarray,
    points: np.ndarray,
    groups: np.ndarray,
    usable: np.ndarray,
    size_cm: tuple[float, float],
) -> np.ndarray:
    """Drop the samples that do not belong to their target's fixation: the
    glance onto the target at its start, half-blinks, tracking glitches."""
    reference = ESTIMATORS["ray"]
    keep = usable.copy()
    for _ in range(3):
        fit = _fit(reference, m[keep], points[keep], size_cm)
        predicted = _predict(fit, reference.terms, m, size_cm)
        for group in np.unique(groups):
            members = groups == group
            if not np.any(keep & members):
                continue
            centre = np.median(predicted[keep & members], axis=0)
            away = _distances(predicted - centre, size_cm)
            limit = _OUTLIER * max(float(np.median(away[keep & members])), 1e-6)
            keep[members] = usable[members] & (away[members] <= limit)
    return keep


def _held_out_error(
    spec: _Estimator,
    m: np.ndarray,
    points: np.ndarray,
    groups: np.ndarray,
    size_cm: tuple[float, float],
) -> float:
    """Mean miss on each calibration target when the model is fitted without
    it, as a fraction of the screen diagonal."""
    misses = []
    for group in np.unique(groups):
        held = groups == group
        fit = _fit(spec, m[~held], points[~held], size_cm)
        predicted = _predict(fit, spec.terms, m[held], size_cm)
        miss = predicted.mean(axis=0, keepdims=True) - points[held][:1]
        misses.append(_distances(miss, size_cm)[0])
    return float(np.mean(misses))


def _choose(cv_errors: dict[str, float]) -> str:
    names = list(ESTIMATORS)
    best = names[0]
    for name in names[1:]:
        if cv_errors[name] < cv_errors[best] * (1.0 - _SWITCH_MARGIN):
            best = name
    return best


def _scatter(
    predicted: np.ndarray, groups: np.ndarray, size_cm: tuple[float, float]
) -> tuple[float, float]:
    """How far predictions stray from their target's mean while the eyes rest:
    frame by frame, and after averaging a third of a second."""
    frames, averages = [], []
    for group in np.unique(groups):
        stray = predicted[groups == group] - predicted[groups == group].mean(axis=0)
        frames.append(_distances(stray, size_cm))
        whole = len(stray) // _WANDER_FRAMES * _WANDER_FRAMES
        if whole:
            blocks = stray[:whole].reshape(-1, _WANDER_FRAMES, 2).mean(axis=1)
            averages.append(_distances(blocks, size_cm))
    noise = float(np.sqrt(np.mean(np.concatenate(frames) ** 2)))
    if not averages:
        return noise, noise
    return noise, float(np.sqrt(np.mean(np.concatenate(averages) ** 2)))


class GazeModel:
    """A fitted mapping from GazeSample to screen point.

    `estimator` names the estimator that was chosen at calibration and
    `cv_error` its mean miss on calibration targets it was not fitted on, as a
    fraction of the screen diagonal; `cv_errors` has that for every candidate.
    `noise` is the scatter of the output from frame to frame while the eyes
    rest, and `wander` what is left of it after averaging a third of a second,
    in the same unit. The gaze pointer sizes its thresholds from those two.
    """

    def __init__(
        self,
        estimator: str,
        ray_coef: np.ndarray | None,
        direct_coef: np.ndarray | None,
        screen_mm: tuple[float, float],
        cv_error: float,
        cv_errors: dict[str, float],
        noise: float,
        wander: float,
    ) -> None:
        if estimator not in ESTIMATORS:
            raise ValueError(f"unknown estimator {estimator!r}")
        self.estimator = estimator
        self.screen_mm = (float(screen_mm[0]), float(screen_mm[1]))
        self.cv_error = cv_error
        self.cv_errors = cv_errors
        self.noise = noise
        self.wander = wander
        self._fit = _Fit(ray_coef, direct_coef)
        self._size_cm = (self.screen_mm[0] / 10.0, self.screen_mm[1] / 10.0)

    def predict(self, sample: GazeSample) -> tuple[float, float]:
        """Screen fractions the user is looking at; outside 0..1 when the gaze
        is off the screen."""
        u, v = self._predict_rows(_measurements([sample]))[0]
        return float(u), float(v)

    def _predict_rows(self, m: np.ndarray) -> np.ndarray:
        return _predict(self._fit, ESTIMATORS[self.estimator].terms, m, self._size_cm)

    def to_dict(self) -> dict:
        """Plain values only, for saving as JSON."""

        def rows(coef: np.ndarray | None) -> list[list[float]] | None:
            return None if coef is None else coef.tolist()

        return {
            "estimator": self.estimator,
            "ray_coef": rows(self._fit.ray_coef),
            "direct_coef": rows(self._fit.direct_coef),
            "screen_mm": list(self.screen_mm),
            "cv_error": self.cv_error,
            "cv_errors": dict(self.cv_errors),
            "noise": self.noise,
            "wander": self.wander,
        }

    @classmethod
    def from_dict(cls, data: dict) -> GazeModel:
        def rows(value: list | None) -> np.ndarray | None:
            return None if value is None else np.array(value, dtype=float).reshape(-1, 2)

        return cls(
            estimator=data["estimator"],
            ray_coef=rows(data["ray_coef"]),
            direct_coef=rows(data["direct_coef"]),
            screen_mm=(data["screen_mm"][0], data["screen_mm"][1]),
            cv_error=float(data["cv_error"]),
            cv_errors={name: float(value) for name, value in data["cv_errors"].items()},
            noise=float(data["noise"]),
            wander=float(data["wander"]),
        )


def fit_gaze_model(
    samples: Sequence[GazeSample],
    targets: Sequence[tuple[float, float]],
    groups: Sequence[Hashable],
    screen_mm: tuple[float, float] = (302.0, 189.0),
) -> GazeModel:
    """Fit a model from calibration data.

    `targets[i]` is the screen point the user was asked to look at when
    `samples[i]` was taken, and `groups[i]` names that calibration target.
    Samples must be in the order they were taken. Blinks, the glance onto each
    target and other stray samples are discarded. Raises ValueError when too
    little usable data is left.
    """
    if not len(samples) == len(targets) == len(groups):
        raise ValueError("samples, targets and groups must have the same length")
    labels = {group: index for index, group in enumerate(dict.fromkeys(groups))}
    return _fit_rows(
        _measurements(samples),
        np.array(targets, dtype=float).reshape(-1, 2),
        np.array([labels[group] for group in groups], dtype=int),
        np.array([s.valid for s in samples], dtype=bool),
        screen_mm,
    )


def _fit_rows(
    m: np.ndarray,
    points: np.ndarray,
    groups: np.ndarray,
    valid: np.ndarray,
    screen_mm: tuple[float, float],
) -> GazeModel:
    size_cm = (screen_mm[0] / 10.0, screen_mm[1] / 10.0)
    usable = valid & np.isfinite(m).all(axis=1) & (m[:, _Z] > 0.0)
    _require_enough(groups, usable)
    keep = _inliers(m, points, groups, usable, size_cm)
    _require_enough(groups, keep)
    m, points, groups = m[keep], points[keep], groups[keep]

    cv_errors = {
        name: _held_out_error(spec, m, points, groups, size_cm)
        for name, spec in ESTIMATORS.items()
    }
    best = _choose(cv_errors)
    fit = _fit(ESTIMATORS[best], m, points, size_cm)
    noise, wander = _scatter(_predict(fit, ESTIMATORS[best].terms, m, size_cm), groups, size_cm)
    return GazeModel(
        estimator=best,
        ray_coef=fit.ray_coef,
        direct_coef=fit.direct_coef,
        screen_mm=screen_mm,
        cv_error=cv_errors[best],
        cv_errors=cv_errors,
        noise=noise,
        wander=wander,
    )


def _require_enough(groups: np.ndarray, usable: np.ndarray) -> None:
    counts = np.bincount(groups[usable], minlength=1)
    if np.count_nonzero(counts >= _MIN_SAMPLES_PER_TARGET) < _MIN_TARGETS:
        raise ValueError(
            f"need at least {_MIN_SAMPLES_PER_TARGET} usable samples on each of "
            f"{_MIN_TARGETS} calibration targets"
        )
