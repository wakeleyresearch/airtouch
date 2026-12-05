"""The three parts together: a simulated user calibrates, then looks around."""

import math
import unittest

import numpy as np

import gaze_sim as sim
from airtouch.calibration import CalibrationSession
from airtouch.gaze_pointer import GazePointer, PointerConfig

DWELL_S = 2.0


class PipelineTest(unittest.TestCase):
    def test_pointer_follows_a_calibrated_user_and_then_rests(self):
        rng = np.random.default_rng(41)
        user, posture = sim.random_user(rng), sim.random_posture(rng)
        noise = sim.Noise.level(0.3)
        session = CalibrationSession()
        sim.follow_prompts(session, user, posture, noise, rng, head_motion=1.0)
        model = session.model
        pointer = GazePointer(
            PointerConfig(noise=model.noise, wander=model.wander, screen_mm=model.screen_mm)
        )

        # Looks to and fro across the screen, in a posture a little different
        # from the one calibrated in.
        places = [(0.2, 0.25), (0.8, 0.7), (0.25, 0.8), (0.75, 0.2)] * 4
        trace = sim.look_at(user, sim.shifted(posture, rng, 0.5), places, DWELL_S, noise, rng)
        per = round(DWELL_S * sim.FPS)
        position, misses, late = None, [], 0
        for i, sample in enumerate(trace.samples()):
            events = pointer.update(model.predict(sample) if sample.valid else None, float(trace.t[i]))
            if events:
                position = (events[-1].x, events[-1].y)
                late += i % per > 1.5 * sim.FPS
            if i % per == per - 1:
                delta = (np.array(position) - trace.gaze[i]) * sim.SCREEN_CM
                misses.append(math.hypot(*delta))

        self.assertLess(np.median(misses), 1.5)  # cm
        self.assertLess(max(misses), 4.0)
        self.assertEqual(late, 0)


if __name__ == "__main__":
    unittest.main()
