import math
import unittest

import numpy as np

import gaze_sim as sim

# No per-user quirks, so the geometry can be checked against hand calculation.
PLAIN = sim.User(kappa_h=0.0, kappa_v=0.0, canthal_drop=0.0, eye_y_gain=1.0, origin=(0.0, 0.0, 0.0))


def observe(gaze, eyes, angles, user=PLAIN) -> np.ndarray:
    count = len(gaze)
    fields, _ = sim.observe(
        user,
        np.array(gaze, dtype=float),
        np.array(eyes, dtype=float),
        np.array(angles, dtype=float),
        np.zeros(count),
        sim.NO_NOISE,
        np.random.default_rng(0),
    )
    return fields


class GeometryTest(unittest.TestCase):
    def test_one_degree_of_eye_rotation_moves_the_iris_seven_thousandths_of_an_eye_width(self):
        step = 55.0 * math.tan(math.radians(1.0)) / sim.SCREEN_CM[0]
        fields = observe([[0.5, 0.0], [0.5 - step, 0.0]], [[0, 0, 55]] * 2, [[0, 0, 0]] * 2)
        self.assertAlmostEqual(fields[1, 0] - fields[0, 0], 0.007, places=3)

    def test_the_users_right_is_the_left_of_the_image(self):
        fields = observe([[0.0, 0.5], [1.0, 0.5]], [[0, 0, 55]] * 2, [[0, 0, 0]] * 2)
        self.assertGreater(fields[0, 0], 0.0)  # screen left: iris toward image right
        self.assertLess(fields[1, 0], 0.0)

    def test_looking_down_the_screen_moves_the_iris_down_the_image(self):
        fields = observe([[0.5, 0.0], [0.5, 1.0]], [[0, 0, 55]] * 2, [[0, 0, 0]] * 2)
        self.assertGreater(fields[1, 1], fields[0, 1])

    def test_head_angles_follow_the_sample_conventions(self):
        forward = sim.rotation(0.3, 0.2, 0.0) @ np.array([0.0, 0.0, -1.0])
        self.assertGreater(forward[0], 0.0)  # positive yaw faces image right
        self.assertGreater(forward[1], 0.0)  # positive pitch faces image bottom
        across = sim.rotation(0.0, 0.0, 0.1) @ np.array([1.0, 0.0, 0.0])
        self.assertGreater(across[1], 0.0)  # positive roll is clockwise with y pointing down

    def test_turning_the_head_shifts_the_iris_between_the_eye_corners(self):
        fields = observe([[0.5, 0.0]] * 2, [[0, 0, 55]] * 2, [[0, 0, 0], [math.radians(5), 0, 0]])
        corner_depth = (PLAIN.inner_depth + PLAIN.outer_depth) / 2
        expected = -corner_depth / PLAIN.eye_width * math.sin(math.radians(5))
        self.assertAlmostEqual(fields[1, 0] - fields[0, 0], expected, places=2)

    def test_reports_head_pose_and_position(self):
        fields = observe([[0.5, 0.5]], [[4.0, -3.0, 50.0]], [[0.1, -0.2, 0.05]])
        np.testing.assert_allclose(fields[0, 2:8], [0.1, -0.2, 0.05, 4.0, -3.0, 50.0], atol=1e-9)


class BehaviourTest(unittest.TestCase):
    def test_blinks_are_marked_invalid_and_close_the_eyes(self):
        rng = np.random.default_rng(1)
        trace = sim.look_at(sim.User(), sim.Posture(), [(0.5, 0.5)], 60.0, sim.NO_NOISE, rng)
        valid = trace.fields[:, 9] > 0
        self.assertTrue(0.01 < 1.0 - valid.mean() < 0.15)
        self.assertLess(trace.fields[~valid, 8].max(), trace.fields[valid, 8].mean())

    def test_the_eyes_take_a_moment_to_reach_a_new_target(self):
        rng = np.random.default_rng(2)
        trace = sim.look_at(sim.User(), sim.Posture(), [(0.2, 0.2), (0.8, 0.8)], 2.0, sim.NO_NOISE, rng)
        second = trace.gaze[trace.group == 1]
        self.assertLess(second[0, 0], 0.3)  # still on the first target
        self.assertAlmostEqual(second[-1, 0], 0.8, delta=0.05)

    def test_noise_levels_span_the_stated_range(self):
        best, worst = sim.Noise.level(0.0), sim.Noise.level(1.0)
        self.assertAlmostEqual(best.eye, 0.002)
        self.assertAlmostEqual(worst.eye, 0.02)
        self.assertAlmostEqual(math.degrees(best.angle), 0.3)
        self.assertAlmostEqual(math.degrees(worst.angle), 2.0)
        self.assertAlmostEqual(best.position, 0.2)
        self.assertAlmostEqual(worst.position, 1.0)

    def test_measured_noise_matches_the_requested_level(self):
        rng = np.random.default_rng(3)
        noise = sim.Noise.level(0.5)
        trace = sim.look_at(
            sim.User(), sim.Posture(), [(0.5, 0.5)], 60.0, noise, rng, sway=0.0, blinks=False
        )
        settled = trace.fields[60:]
        self.assertAlmostEqual(settled[:, 0].std() / noise.eye, 1.0, delta=0.15)
        self.assertAlmostEqual(settled[:, 2].std() / noise.angle, 1.0, delta=0.15)

    def test_layouts_have_the_requested_number_of_distinct_targets(self):
        for count in (5, 9, 13, 16):
            self.assertEqual(len(set(sim.layout(count))), count)


if __name__ == "__main__":
    unittest.main()
