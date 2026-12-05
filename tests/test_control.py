import unittest
from dataclasses import dataclass

from airtouch.control import HandSchedule, Pipeline
from airtouch.features import GazeSample
from airtouch.gesture import INDEX_TIP, MIDDLE_MCP, THUMB_TIP, Config, Hand, Kind, TouchEngine

FRAME = 1 / 30
OPEN, CLOSED = 0.8, 0.1
FULL = Config(box=(0.0, 0.0, 1.0, 1.0))


def hand_at(screen_x: float, screen_y: float, pinch: float = OPEN) -> Hand:
    """A hand whose pointer sits at the given screen fraction under FULL."""
    image = [(1.0 - screen_x, screen_y)] * 21  # the camera sees a mirror image
    world = [(0.0, 0.0, 0.0)] * 21
    world[MIDDLE_MCP] = (0.0, 0.1, 0.0)
    world[THUMB_TIP] = (0.0, 0.0, 0.0)
    world[INDEX_TIP] = (pinch * 0.1, 0.0, 0.0)
    return Hand(image=image, world=world)


def looking_at(u: float, v: float, valid: bool = True) -> "FakeFace":
    """A face whose sample the fake model reads straight back as (u, v)."""
    return FakeFace(GazeSample(u, v, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 0.3, valid))


@dataclass
class FakeFace:
    sample: GazeSample


class FakeModel:
    """Stands in for a calibrated model: no scatter, eye offsets are the gaze point."""

    noise = 0.02
    wander = 0.01
    screen_mm = (302.0, 189.0)

    def predict(self, sample: GazeSample) -> tuple[float, float]:
        return sample.eye_x, sample.eye_y


class Scripted:
    """A tracker that reports what the test last set, and counts its runs."""

    def __init__(self) -> None:
        self.seen = None
        self.runs = 0

    def detect(self, frame: object, t: float):
        self.runs += 1
        return self.seen


class Rig:
    """A pipeline with scripted trackers, driven one camera frame at a time."""

    def __init__(self, hands: bool = True, eyes: bool = True) -> None:
        self.hands = Scripted() if hands else None
        self.faces = Scripted() if eyes else None
        self.pipeline = Pipeline(
            hands=self.hands,
            engine=TouchEngine(FULL) if hands else None,
            faces=self.faces,
            model=FakeModel() if eyes else None,
        )
        self.t = 0.0

    def frames(self, count: int, hand: Hand | None = None, face: FakeFace | None = None) -> list:
        events = []
        for _ in range(count):
            if self.hands is not None:
                self.hands.seen = hand
            if self.faces is not None:
                self.faces.seen = face
            self.t += FRAME
            events += self.pipeline.process(None, self.t)
        return events


def run(schedule: HandSchedule, outcomes: list[bool]) -> list[bool]:
    """Feed one outcome per frame (used only on frames the tracker runs on);
    returns which frames it ran on."""
    ran = []
    for found in outcomes:
        due = schedule.due()
        ran.append(due)
        if due:
            schedule.record(found)
    return ran


class HandScheduleTest(unittest.TestCase):
    def test_checks_the_first_frame_then_every_nth_while_nothing_is_found(self):
        ran = run(HandSchedule(search_every=3, lost_frames=5), [False] * 10)
        self.assertEqual(ran, [True, False, False, True, False, False, True, False, False, True])

    def test_runs_on_every_frame_once_a_hand_is_found(self):
        ran = run(HandSchedule(search_every=4, lost_frames=5), [True] * 6)
        self.assertEqual(ran, [True] * 6)

    def test_keeps_checking_every_frame_until_the_touch_engine_has_given_up(self):
        schedule = HandSchedule(search_every=4, lost_frames=3)
        ran = run(schedule, [True] + [False] * 8)
        # found, then three misses on consecutive frames, then back to every 4th
        self.assertEqual(ran, [True, True, True, True, False, False, False, True, False])

    def test_brief_dropout_does_not_fall_back_to_searching(self):
        schedule = HandSchedule(search_every=4, lost_frames=3)
        ran = run(schedule, [True, False, False, True, True, False, False, True])
        self.assertEqual(ran, [True] * 8)

    def test_searching_on_every_frame_skips_nothing(self):
        ran = run(HandSchedule(search_every=1, lost_frames=5), [False] * 5)
        self.assertEqual(ran, [True] * 5)


class PipelineTest(unittest.TestCase):
    def test_eyes_move_the_pointer_when_no_hand_is_in_view(self):
        rig = Rig()
        events = rig.frames(10, face=looking_at(0.3, 0.6))
        self.assertTrue(events)
        self.assertTrue(all(e.kind is Kind.HOVER for e in events))
        self.assertAlmostEqual(events[-1].x, 0.3, places=3)
        self.assertAlmostEqual(events[-1].y, 0.6, places=3)
        self.assertEqual(rig.pipeline.eye_pointer, (events[-1].x, events[-1].y))

    def test_eyes_follow_to_a_new_place(self):
        rig = Rig()
        rig.frames(30, face=looking_at(0.2, 0.3))
        events = rig.frames(10, face=looking_at(0.8, 0.7))
        self.assertTrue(events)
        self.assertAlmostEqual(events[-1].x, 0.8, places=3)

    def test_hand_in_view_silences_the_eyes(self):
        rig = Rig()
        rig.frames(30, face=looking_at(0.2, 0.3))
        events = rig.frames(30, hand=hand_at(0.5, 0.5), face=looking_at(0.8, 0.7))
        # Only the hand's own position is reported, never the place the eyes went to.
        self.assertTrue(events)
        for event in events:
            self.assertAlmostEqual(event.x, 0.5, places=2)
            self.assertAlmostEqual(event.y, 0.5, places=2)

    def test_eyes_do_not_snatch_the_pointer_back_when_the_hand_leaves(self):
        rig = Rig()
        rig.frames(30, face=looking_at(0.2, 0.3))
        rig.frames(30, hand=hand_at(0.5, 0.5), face=looking_at(0.5, 0.5))
        # The hand goes down and the eyes drift off at once: for the eyes, that
        # is where the pointer now is, not a new place to send it.
        self.assertEqual(rig.frames(90, face=looking_at(0.8, 0.7)), [])

    def test_eyes_take_over_again_once_they_rest_somewhere_new(self):
        rig = Rig()
        rig.frames(30, hand=hand_at(0.5, 0.5), face=looking_at(0.8, 0.7))
        rig.frames(60, face=looking_at(0.8, 0.7))
        events = rig.frames(10, face=looking_at(0.2, 0.3))
        self.assertTrue(events)
        self.assertAlmostEqual(events[-1].x, 0.2, places=3)

    def test_pinch_still_touches_while_the_eye_tracker_runs(self):
        rig = Rig()
        rig.frames(10, hand=hand_at(0.4, 0.4), face=looking_at(0.8, 0.7))
        events = rig.frames(5, hand=hand_at(0.4, 0.4, CLOSED), face=looking_at(0.8, 0.7))
        events += rig.frames(5, hand=hand_at(0.4, 0.4), face=looking_at(0.8, 0.7))
        kinds = [e.kind for e in events if e.kind is not Kind.HOVER]
        self.assertEqual(kinds, [Kind.DOWN, Kind.UP])

    def test_touch_is_lifted_when_the_hand_vanishes_mid_pinch(self):
        rig = Rig()
        rig.frames(10, hand=hand_at(0.4, 0.4), face=looking_at(0.8, 0.7))
        rig.frames(5, hand=hand_at(0.4, 0.4, CLOSED), face=looking_at(0.8, 0.7))
        events = rig.frames(FULL.lost_frames + 1, face=looking_at(0.8, 0.7))
        self.assertEqual([e.kind for e in events], [Kind.UP])

    def test_blinks_and_a_lost_face_move_nothing(self):
        rig = Rig()
        rig.frames(30, face=looking_at(0.2, 0.3))
        self.assertEqual(rig.frames(5, face=looking_at(0.9, 0.9, valid=False)), [])
        self.assertIsNone(rig.pipeline.gaze)
        self.assertEqual(rig.frames(5, face=None), [])

    def test_eyes_keep_the_pointer_off_the_screen_edge(self):
        rig = Rig()
        events = rig.frames(10, face=looking_at(-0.05, -0.05))  # beyond the top-left corner
        self.assertTrue(events)
        for event in events:
            self.assertGreater(event.x, 0.0)
            self.assertGreater(event.y, 0.0)
        events = rig.frames(10, face=looking_at(1.05, 1.05))
        self.assertTrue(events)
        self.assertLess(events[-1].x, 1.0)
        self.assertLess(events[-1].y, 1.0)

    def test_hand_search_is_thinned_only_while_the_eye_tracker_runs(self):
        both, touch_only = Rig(), Rig(eyes=False)
        both.frames(30, face=looking_at(0.5, 0.5))
        touch_only.frames(30)
        self.assertEqual(both.hands.runs, 10)
        self.assertEqual(both.faces.runs, 30)
        self.assertEqual(touch_only.hands.runs, 30)

    def test_touch_alone_works_as_before(self):
        rig = Rig(eyes=False)
        events = rig.frames(10, hand=hand_at(0.4, 0.4))
        events += rig.frames(5, hand=hand_at(0.4, 0.4, CLOSED))
        self.assertIn(Kind.HOVER, [e.kind for e in events])
        self.assertIn(Kind.DOWN, [e.kind for e in events])

    def test_eyes_alone_work_without_a_hand_tracker(self):
        rig = Rig(hands=False)
        events = rig.frames(10, face=looking_at(0.3, 0.6))
        self.assertTrue(events)

    def test_a_tracker_without_its_interpreter_is_refused(self):
        with self.assertRaises(ValueError):
            Pipeline(hands=Scripted())
        with self.assertRaises(ValueError):
            Pipeline(faces=Scripted())


if __name__ == "__main__":
    unittest.main()
