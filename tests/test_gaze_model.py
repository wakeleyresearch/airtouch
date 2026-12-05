import json
import math
import unittest

import numpy as np

import gaze_sim as sim
from airtouch.features import GazeSample
from airtouch.gaze_model import fit_gaze_model

DIAGONAL_CM = math.hypot(*sim.SCREEN_CM)
SETTLE_FRAMES = round(0.7 * sim.FPS)


def calibration(user, posture, noise, rng, head_motion=1.0, per_target_s=3.0, settle=True):
    """Samples, targets and groups of a nine-dot calibration. With `settle`,
    the first 0.7 s on each dot are left out, as CalibrationSession does."""
    trace = sim.look_at(user, posture, sim.layout(9), per_target_s, noise, rng, head_motion=head_motion)
    keep = np.ones(len(trace.t), dtype=bool)
    if settle:
        keep = np.arange(len(trace.t)) % round(per_target_s * sim.FPS) >= SETTLE_FRAMES
    samples = [s for s, k in zip(trace.samples(), keep) if k]
    return samples, [tuple(p) for p in trace.target[keep]], trace.group[keep].tolist()


def miss_cm(model, user, posture, noise, rng, fixations=20) -> float:
    """Mean distance between where the user looks and the model's answer,
    averaged over the second half of each one-second fixation."""
    points = rng.uniform(0.05, 0.95, (fixations, 2))
    trace = sim.look_at(user, posture, points, 1.0, noise, rng)
    samples = trace.samples()
    per = round(sim.FPS)
    misses = []
    for k in range(fixations):
        rows = [i for i in range(k * per + per // 2, (k + 1) * per) if samples[i].valid]
        predicted = np.mean([model.predict(samples[i]) for i in rows], axis=0)
        delta = (predicted - trace.gaze[rows].mean(axis=0)) * sim.SCREEN_CM
        misses.append(math.hypot(*delta))
    return float(np.mean(misses))


class FitTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)
        self.user = sim.random_user(self.rng)
        self.posture = sim.random_posture(self.rng)

    def fit(self, noise=sim.NO_NOISE, **options):
        return fit_gaze_model(*calibration(self.user, self.posture, noise, self.rng, **options))

    def test_recovers_where_the_user_looks(self):
        model = self.fit()
        self.assertLess(miss_cm(model, self.user, self.posture, sim.NO_NOISE, self.rng), 0.6)

    def test_keeps_working_when_the_user_sits_differently(self):
        model = self.fit()
        moved = sim.shifted(self.posture, self.rng)
        self.assertLess(miss_cm(model, self.user, moved, sim.NO_NOISE, self.rng), 1.2)

    def test_prefers_the_geometric_estimator(self):
        model = self.fit(sim.Noise.level(0.3))
        self.assertIn(model.estimator, ("ray", "ray+fit"))
        self.assertEqual(set(model.cv_errors), {"ray", "ray+fit", "eye+head", "eye"})
        self.assertEqual(model.cv_error, model.cv_errors[model.estimator])

    def test_gaze_beyond_the_screen_edge_is_reported_outside_it(self):
        model = self.fit()
        trace = sim.look_at(
            self.user, self.posture, [(1.25, 0.5), (-0.25, 0.5)], 1.0, sim.NO_NOISE, self.rng, blinks=False
        )
        right, left = trace.samples()[29], trace.samples()[59]
        self.assertGreater(model.predict(right)[0], 1.1)
        self.assertLess(model.predict(left)[0], -0.1)

    def test_glances_blinks_and_glitches_do_not_spoil_the_fit(self):
        noise = sim.Noise.level(0.2)
        clean = self.fit(noise)
        samples, targets, groups = calibration(self.user, self.posture, noise, self.rng, settle=False)
        for i in self.rng.choice(len(samples), len(samples) // 12, replace=False):
            wild = self.rng.normal(0.0, 0.2, 2)
            samples[i] = _with_eyes(samples[i], *wild)
        spoiled = fit_gaze_model(samples, targets, groups)
        baseline = miss_cm(clean, self.user, self.posture, noise, np.random.default_rng(5))
        self.assertLess(miss_cm(spoiled, self.user, self.posture, noise, np.random.default_rng(5)), baseline + 0.3)

    def test_invalid_samples_are_ignored(self):
        samples, targets, groups = calibration(self.user, self.posture, sim.Noise.level(0.2), self.rng)
        model = fit_gaze_model(samples, targets, groups)
        garbage = GazeSample(9.0, -9.0, 3.0, 3.0, 3.0, 500.0, 500.0, 1.0, 0.0, valid=False)
        missing = GazeSample(*[float("nan")] * 9, valid=True)
        polluted = fit_gaze_model(
            samples + [garbage, missing] * 20, targets + [(0.5, 0.5)] * 40, groups + [0] * 40
        )
        probe = samples[100]
        np.testing.assert_allclose(polluted.predict(probe), model.predict(probe), atol=1e-9)

    def test_error_estimate_matches_later_use_in_the_same_posture(self):
        noise = sim.Noise.level(0.5)
        model = self.fit(noise)
        actual = miss_cm(model, self.user, self.posture, noise, self.rng, fixations=40)
        self.assertLess(actual, 2.0 * model.cv_error * DIAGONAL_CM)
        self.assertGreater(actual, 0.5 * model.cv_error * DIAGONAL_CM)

    def test_reports_how_noisy_its_output_is(self):
        quiet, loud = self.fit(sim.Noise.level(0.0)), self.fit(sim.Noise.level(1.0))
        self.assertGreater(loud.noise, 3.0 * quiet.noise)
        self.assertLess(loud.wander, loud.noise)
        self.assertGreater(loud.wander, 0.0)

    def test_survives_saving_as_json(self):
        model = self.fit(sim.Noise.level(0.3))
        restored = type(model).from_dict(json.loads(json.dumps(model.to_dict())))
        probe = calibration(self.user, self.posture, sim.NO_NOISE, self.rng)[0][50]
        np.testing.assert_allclose(restored.predict(probe), model.predict(probe), atol=1e-12)
        self.assertEqual(restored.estimator, model.estimator)
        self.assertEqual(restored.cv_error, model.cv_error)
        self.assertEqual(restored.to_dict(), model.to_dict())

    def test_too_little_data_is_refused(self):
        samples, targets, groups = calibration(self.user, self.posture, sim.NO_NOISE, self.rng)
        three = [i for i, group in enumerate(groups) if group < 3]
        with self.assertRaises(ValueError):
            fit_gaze_model([samples[i] for i in three], [targets[i] for i in three], [groups[i] for i in three])
        with self.assertRaises(ValueError):
            fit_gaze_model(samples, targets[:-1], groups)
        with self.assertRaises(ValueError):
            fit_gaze_model([], [], [])


class MismatchedTrackerTest(unittest.TestCase):
    def test_falls_back_when_head_angles_contradict_the_geometry(self):
        """A tracker that reports yaw and pitch with the opposite sign breaks
        the geometric estimator; the held-out targets reveal it."""
        rng = np.random.default_rng(21)
        user, posture = sim.random_user(rng), sim.random_posture(rng)
        samples, targets, groups = calibration(user, posture, sim.Noise.level(0.2), rng)
        flipped = [_with_head(s, -s.yaw, -s.pitch) for s in samples]
        model = fit_gaze_model(flipped, targets, groups)
        self.assertNotEqual(model.estimator, "ray")
        self.assertLess(model.cv_error, 0.85 * model.cv_errors["ray"])


def _with_eyes(sample: GazeSample, eye_x: float, eye_y: float) -> GazeSample:
    return GazeSample(eye_x, eye_y, sample.yaw, sample.pitch, sample.roll, sample.x, sample.y,
                      sample.z, sample.openness, sample.valid)


def _with_head(sample: GazeSample, yaw: float, pitch: float) -> GazeSample:
    return GazeSample(sample.eye_x, sample.eye_y, yaw, pitch, sample.roll, sample.x, sample.y,
                      sample.z, sample.openness, sample.valid)


if __name__ == "__main__":
    unittest.main()
