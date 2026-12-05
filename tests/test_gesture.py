import unittest

from airtouch.gesture import (
    INDEX_TIP,
    MIDDLE_MCP,
    THUMB_TIP,
    Config,
    Hand,
    Kind,
    TouchEngine,
    map_to_screen,
)

FRAME = 1 / 30
OPEN, CLOSED = 0.8, 0.1
# The whole camera frame maps to the screen, so expected positions are easy to read.
FULL = Config(box=(0.0, 0.0, 1.0, 1.0))


def hand_at(screen_x: float, screen_y: float, pinch: float) -> Hand:
    """A hand whose pointer sits at the given screen fraction under FULL."""
    camera_x = 1.0 - screen_x  # the camera sees a mirror image
    image = [(camera_x, screen_y)] * 21
    world = [(0.0, 0.0, 0.0)] * 21
    world[MIDDLE_MCP] = (0.0, 0.1, 0.0)  # 10 cm palm
    world[THUMB_TIP] = (0.0, 0.0, 0.0)
    world[INDEX_TIP] = (pinch * 0.1, 0.0, 0.0)
    return Hand(image=image, world=world)


class Session:
    """Drives an engine one camera frame at a time."""

    def __init__(self, config: Config = FULL) -> None:
        self.engine = TouchEngine(config)
        self.t = 0.0

    def frame(self, hand: Hand | None) -> list:
        self.t += FRAME
        return self.engine.update(hand, self.t)

    def frames(self, hand: Hand | None, count: int) -> list:
        return [event for _ in range(count) for event in self.frame(hand)]


class MapToScreenTest(unittest.TestCase):
    def test_mirrors_horizontally(self):
        self.assertEqual(map_to_screen(0.25, 0.5, FULL.box), (0.75, 0.5))

    def test_box_edges_map_to_screen_edges(self):
        box = (0.25, 0.15, 0.75, 0.65)
        u, v = map_to_screen(0.75, 0.15, box)  # mirrored x = 0.25: left edge of the box
        self.assertAlmostEqual(u, 0.0)
        self.assertAlmostEqual(v, 0.0)

    def test_outside_the_box_is_clamped(self):
        self.assertEqual(map_to_screen(0.0, 2.0, (0.25, 0.15, 0.75, 0.65)), (1.0, 1.0))


class TouchEngineTest(unittest.TestCase):
    def test_open_hand_hovers(self):
        events = Session().frame(hand_at(0.3, 0.6, OPEN))
        self.assertEqual([e.kind for e in events], [Kind.HOVER])
        self.assertAlmostEqual(events[0].x, 0.3)
        self.assertAlmostEqual(events[0].y, 0.6)

    def test_still_hand_does_not_keep_moving_the_pointer(self):
        session = Session()
        session.frame(hand_at(0.3, 0.6, OPEN))
        self.assertEqual(session.frames(hand_at(0.3, 0.6, OPEN), 10), [])

    def test_pinch_and_release_is_one_tap(self):
        session = Session()
        session.frames(hand_at(0.5, 0.5, OPEN), 5)
        events = session.frames(hand_at(0.5, 0.5, CLOSED), 5)
        events += session.frames(hand_at(0.5, 0.5, OPEN), 5)
        kinds = [e.kind for e in events if e.kind is not Kind.HOVER]
        self.assertEqual(kinds, [Kind.DOWN, Kind.UP])

    def test_single_noisy_frame_is_not_a_tap(self):
        session = Session()
        session.frames(hand_at(0.5, 0.5, OPEN), 5)
        session.frame(hand_at(0.5, 0.5, CLOSED))
        events = session.frames(hand_at(0.5, 0.5, OPEN), 5)
        self.assertNotIn(Kind.DOWN, [e.kind for e in events])

    def test_tap_lands_where_the_pointer_was_before_the_pinch(self):
        session = Session()
        session.frames(hand_at(0.5, 0.5, OPEN), 10)
        # Closing the fingers knocks the pointer sideways.
        events = session.frames(hand_at(0.53, 0.5, CLOSED), 2)
        down = next(e for e in events if e.kind is Kind.DOWN)
        self.assertAlmostEqual(down.x, 0.5, places=2)

    def test_small_wobble_while_pinched_stays_a_tap(self):
        session = Session()
        session.frames(hand_at(0.5, 0.5, OPEN), 5)
        session.frames(hand_at(0.5, 0.5, CLOSED), 5)
        events = session.frames(hand_at(0.505, 0.5, CLOSED), 10)
        self.assertEqual(events, [])

    def test_moving_while_pinched_drags(self):
        session = Session()
        session.frames(hand_at(0.5, 0.5, OPEN), 5)
        session.frames(hand_at(0.5, 0.5, CLOSED), 5)
        events = session.frames(hand_at(0.8, 0.5, CLOSED), 30)
        self.assertTrue(events)
        self.assertTrue(all(e.kind is Kind.MOVE for e in events))
        self.assertAlmostEqual(events[-1].x, 0.8, places=2)
        xs = [e.x for e in events]
        self.assertEqual(xs, sorted(xs))

    def test_losing_the_hand_lifts_the_touch(self):
        session = Session()
        session.frames(hand_at(0.5, 0.5, OPEN), 5)
        session.frames(hand_at(0.5, 0.5, CLOSED), 5)
        self.assertTrue(session.engine.touching)
        events = session.frames(None, FULL.lost_frames)
        self.assertEqual([e.kind for e in events], [Kind.UP])
        self.assertFalse(session.engine.touching)

    def test_brief_tracking_dropout_keeps_the_touch(self):
        session = Session()
        session.frames(hand_at(0.5, 0.5, OPEN), 5)
        session.frames(hand_at(0.5, 0.5, CLOSED), 5)
        self.assertEqual(session.frames(None, FULL.lost_frames - 1), [])
        self.assertTrue(session.engine.touching)


if __name__ == "__main__":
    unittest.main()
