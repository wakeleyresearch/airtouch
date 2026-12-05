import math
import unittest

import numpy as np

from airtouch.gesture import Event, Kind
from airtouch.gaze_pointer import GazePointer, PointerConfig

FRAME = 1 / 30
SCREEN_MM = (302.0, 189.0)
DIAGONAL = math.hypot(*SCREEN_MM)
# Gaze scatter of about 0.7 cm per frame, half of which averaging removes.
CONFIG = PointerConfig(noise=0.02, wander=0.01)


class Eyes:
    """Drives a pointer one camera frame at a time with a noisy gaze."""

    def __init__(self, config: PointerConfig = CONFIG, seed: int = 0, noise: float | None = None) -> None:
        self.pointer = GazePointer(config)
        self.rng = np.random.default_rng(seed)
        self.noise = config.noise if noise is None else noise
        self.t = 0.0

    def frame(self, point: tuple[float, float] | None) -> list[Event]:
        self.t += FRAME
        return self.pointer.update(point, self.t)

    def look(self, u: float, v: float, seconds: float) -> list[Event]:
        """Rest the eyes on (u, v), measured with noise."""
        events = []
        for _ in range(round(seconds / FRAME)):
            du, dv = self.rng.normal(0.0, self.noise / math.sqrt(2.0), 2) * DIAGONAL
            events += self.frame((u + du / SCREEN_MM[0], v + dv / SCREEN_MM[1]))
        return events

    def lose(self, seconds: float) -> list[Event]:
        return [e for _ in range(round(seconds / FRAME)) for e in self.frame(None)]


def distance(event: Event, u: float, v: float) -> float:
    """From a pointer move to a screen point, as a fraction of the diagonal."""
    return math.hypot((event.x - u) * SCREEN_MM[0], (event.y - v) * SCREEN_MM[1]) / DIAGONAL


class GazePointerTest(unittest.TestCase):
    def test_first_look_places_the_pointer(self):
        events = Eyes().look(0.3, 0.6, 0.2)
        self.assertTrue(events)
        self.assertTrue(all(e.kind is Kind.HOVER for e in events))
        self.assertLess(distance(events[-1], 0.3, 0.6), 0.03)

    def test_follows_the_eyes_to_a_new_place_within_a_few_frames(self):
        eyes = Eyes()
        eyes.look(0.2, 0.3, 2.0)
        events = eyes.look(0.8, 0.7, 4 * FRAME)
        self.assertTrue(events)
        self.assertLess(distance(events[-1], 0.8, 0.7), 0.04)

    def test_goes_silent_once_it_has_settled(self):
        for seed in range(5):
            eyes = Eyes(seed=seed)
            eyes.look(0.5, 0.5, CONFIG.refine_s + 0.2)
            self.assertEqual(eyes.look(0.5, 0.5, 60.0), [])

    def test_stays_silent_with_a_very_noisy_gaze_too(self):
        config = PointerConfig(noise=0.08, wander=0.04)
        for seed in range(5):
            eyes = Eyes(config, seed=seed)
            eyes.look(0.5, 0.5, config.refine_s + 0.2)
            self.assertEqual(eyes.look(0.5, 0.5, 60.0), [])

    def test_sharpens_its_position_before_going_silent(self):
        first, last = [], []
        for seed in range(40):
            eyes = Eyes(seed=seed)
            eyes.look(0.2, 0.3, 2.0)
            events = eyes.look(0.8, 0.7, 2.0)
            first.append(distance(events[0], 0.8, 0.7))
            last.append(distance(events[-1], 0.8, 0.7))
        self.assertLess(np.mean(last), 0.6 * np.mean(first))

    def test_looking_around_nearby_does_not_move_the_pointer(self):
        eyes = Eyes()
        eyes.look(0.5, 0.5, 2.0)
        nearby = 0.5 + 0.06 * DIAGONAL / SCREEN_MM[0]  # 0.06 of the diagonal, under min_jump
        self.assertEqual(eyes.look(nearby, 0.5, 5.0), [])

    def test_one_wild_frame_is_ignored(self):
        eyes = Eyes()
        eyes.look(0.5, 0.5, 2.0)
        self.assertEqual(eyes.frame((0.95, 0.05)), [])
        self.assertEqual(eyes.look(0.5, 0.5, 2.0), [])

    def test_a_blink_does_not_move_the_pointer(self):
        eyes = Eyes()
        eyes.look(0.5, 0.5, 2.0)
        self.assertEqual(eyes.lose(0.2), [])
        # A reopening eye is measured too low on the screen for a frame or two.
        self.assertEqual(eyes.frame((0.5, 0.8)) + eyes.frame((0.5, 0.75)), [])
        self.assertEqual(eyes.look(0.5, 0.5, 2.0), [])

    def test_losing_the_face_and_returning_to_the_same_place_is_no_move(self):
        eyes = Eyes()
        eyes.look(0.5, 0.5, 2.0)
        self.assertEqual(eyes.lose(5.0), [])
        self.assertEqual(eyes.look(0.5, 0.5, 2.0), [])

    def test_a_frame_caught_mid_flight_is_not_a_landing(self):
        eyes = Eyes()
        eyes.look(0.2, 0.2, 2.0)
        events = eyes.frame((0.5, 0.5)) + eyes.look(0.8, 0.8, 1.0)
        self.assertTrue(events)
        self.assertGreater(min(distance(e, 0.5, 0.5) for e in events), 0.2)

    def test_looking_away_from_the_screen_leaves_the_pointer_alone(self):
        eyes = Eyes()
        eyes.look(0.5, 0.5, 2.0)
        self.assertEqual(eyes.look(0.5, 1.6, 3.0), [])  # down at the keyboard
        self.assertTrue(eyes.look(0.2, 0.2, 0.5))

    def test_positions_stay_on_the_screen(self):
        events = Eyes().look(1.06, -0.05, 1.0)
        self.assertEqual(events, [Event(Kind.HOVER, 1.0, 0.0)])

    def test_hand_on_the_touchpad_silences_the_pointer(self):
        eyes = Eyes()
        eyes.look(0.2, 0.2, 2.0)
        eyes.look(0.7, 0.6, 3 * FRAME)  # just landed: still sharpening
        eyes.pointer.hands_on(eyes.t)
        self.assertEqual(eyes.look(0.7, 0.6, 2.0), [])

    def test_eyes_following_a_hand_steered_pointer_do_not_pull_it_back(self):
        eyes = Eyes()
        eyes.look(0.3, 0.5, 2.0)
        # The hand drags the pointer a long way while the eyes follow it.
        events = []
        for u in np.linspace(0.3, 0.7, 30):
            eyes.pointer.hands_on(eyes.t)
            events += eyes.look(float(u), 0.5, FRAME)
        events += eyes.look(0.7, 0.5, 3.0)
        self.assertEqual(events, [])
        # The next real glance elsewhere moves it again.
        self.assertTrue(eyes.look(0.2, 0.2, 0.5))

    def test_a_broken_estimate_is_treated_as_no_estimate(self):
        eyes = Eyes()
        eyes.look(0.5, 0.5, 2.0)
        self.assertEqual(eyes.frame((math.nan, 0.5)) + eyes.frame((0.5, math.inf)), [])
        self.assertEqual(eyes.look(0.5, 0.5, 1.0), [])
        self.assertTrue(eyes.look(0.2, 0.2, 0.5))

    def test_reset_starts_from_scratch(self):
        eyes = Eyes()
        eyes.look(0.5, 0.5, 2.0)
        eyes.pointer.reset()
        self.assertTrue(eyes.look(0.5, 0.5, 0.2))


if __name__ == "__main__":
    unittest.main()
