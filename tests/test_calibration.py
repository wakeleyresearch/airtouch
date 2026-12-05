import math
import unittest

import numpy as np

import gaze_sim as sim
from airtouch.calibration import DEFAULT_TARGETS, CalibrationSession, Prompt
from airtouch.features import GazeSample

FRAME = 1 / 30
LOOKING = GazeSample(0.01, 0.05, 0.0, -0.1, 0.0, 0.0, -5.0, 55.0, 0.3, valid=True)
BLINKING = GazeSample(0.01, 0.2, 0.0, -0.1, 0.0, 0.0, -5.0, 55.0, 0.02, valid=False)


class Recorder:
    """Passes frames to a session and remembers what it asked to be shown."""

    def __init__(self, session: CalibrationSession) -> None:
        self.session = session
        self.prompts: list[Prompt] = []
        self.t = 0.0

    def update(self, sample: GazeSample | None, t: float) -> Prompt:
        self.prompts.append(self.session.update(sample, t))
        return self.prompts[-1]

    def frames(self, sample: GazeSample | None, seconds: float) -> Prompt:
        for _ in range(round(seconds / FRAME)):
            self.t += FRAME
            self.update(sample, self.t)
        return self.prompts[-1]


class SimulatedUserTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        self.recorder = Recorder(CalibrationSession())
        self.seconds = sim.follow_prompts(
            self.recorder, sim.random_user(rng), sim.random_posture(rng), sim.Noise.level(0.3), rng,
            head_motion=1.0,
        )

    def test_finishes_with_a_model_and_an_error_estimate(self):
        session = self.recorder.session
        self.assertTrue(session.finished)
        self.assertIsNone(session.failure)
        self.assertTrue(0.0 < session.model.cv_error < 0.05)
        last = self.recorder.prompts[-1]
        self.assertTrue(last.finished)
        self.assertIsNone(last.target)
        self.assertIn("cm", last.instruction)

    def test_takes_about_half_a_minute(self):
        self.assertTrue(25.0 < self.seconds < 40.0)

    def test_shows_every_target_once_in_order(self):
        shown = [p.target for p in self.recorder.prompts if not p.finished]
        distinct = [t for i, t in enumerate(shown) if i == 0 or t != shown[i - 1]]
        self.assertEqual(tuple(distinct), DEFAULT_TARGETS)

    def test_progress_only_grows_and_ends_complete(self):
        progress = [p.progress for p in self.recorder.prompts]
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[0], 0.0)
        self.assertEqual(progress[-1], 1.0)


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.recorder = Recorder(CalibrationSession(settle_s=0.7, collect_s=2.3))

    def test_waits_for_a_face_before_starting(self):
        prompt = self.recorder.frames(None, 3.0)
        self.assertEqual(prompt.target, DEFAULT_TARGETS[0])
        self.assertEqual(prompt.dwell, 0.0)
        self.assertIn("face", prompt.instruction)

    def test_time_for_the_eyes_to_arrive_is_not_recorded(self):
        self.assertEqual(self.recorder.frames(LOOKING, 0.6).dwell, 0.0)
        self.assertGreater(self.recorder.frames(LOOKING, 0.5).dwell, 0.0)

    def test_moves_on_after_enough_looking(self):
        prompt = self.recorder.frames(LOOKING, 0.7 + 2.3 + 0.2)
        self.assertEqual(prompt.target, DEFAULT_TARGETS[1])
        self.assertAlmostEqual(prompt.progress, 1 / len(DEFAULT_TARGETS), places=2)

    def test_blinks_stretch_a_target(self):
        self.recorder.frames(LOOKING, 1.5)
        before = self.recorder.prompts[-1].dwell
        prompt = self.recorder.frames(BLINKING, 3.0)
        self.assertEqual(prompt.dwell, before)
        self.assertEqual(prompt.target, DEFAULT_TARGETS[0])

    def test_losing_the_face_starts_the_dot_over(self):
        self.recorder.frames(LOOKING, 2.0)
        prompt = self.recorder.frames(None, 1.0)
        self.assertEqual(prompt.target, DEFAULT_TARGETS[0])
        self.assertEqual(prompt.dwell, 0.0)
        self.assertIn("face", prompt.instruction)
        # Back again: the eyes get their arrival time once more.
        self.assertEqual(self.recorder.frames(LOOKING, 0.6).dwell, 0.0)
        self.assertEqual(self.recorder.frames(LOOKING, 2.6).target, DEFAULT_TARGETS[1])

    def test_a_few_dropped_frames_do_not_start_the_dot_over(self):
        self.recorder.frames(LOOKING, 2.0)
        before = self.recorder.prompts[-1]
        after = self.recorder.frames(None, 0.3)
        self.assertEqual(after.dwell, before.dwell)
        self.assertEqual(after.instruction, before.instruction)

    def test_cancelling_ends_without_a_model(self):
        self.recorder.frames(LOOKING, 5.0)
        self.recorder.session.cancel()
        prompt = self.recorder.frames(LOOKING, 1.0)
        self.assertTrue(prompt.finished)
        self.assertIsNone(prompt.target)
        self.assertEqual(prompt.instruction, "Calibration cancelled")
        self.assertTrue(self.recorder.session.cancelled)
        self.assertIsNone(self.recorder.session.model)

    def test_unusable_measurements_end_in_a_stated_failure(self):
        broken = GazeSample(*[math.nan] * 9, valid=True)
        prompt = self.recorder.frames(broken, len(DEFAULT_TARGETS) * 3.2)
        self.assertTrue(prompt.finished)
        self.assertIsNone(self.recorder.session.model)
        self.assertTrue(prompt.instruction.startswith("Calibration failed: need at least"))

    def test_a_stare_that_never_moves_does_not_crash(self):
        """Every dot gets the same measurement: there is nothing to fit, but a
        model of some kind must still come back, with an error that says so."""
        prompt = self.recorder.frames(LOOKING, len(DEFAULT_TARGETS) * 3.2)
        self.assertTrue(prompt.finished)
        model = self.recorder.session.model
        self.assertIsNotNone(model)
        self.assertGreater(model.cv_error, 0.2)


if __name__ == "__main__":
    unittest.main()
