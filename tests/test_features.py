import json
import math
import unittest
from pathlib import Path

from airtouch.features import (
    EYES,
    MIN_OPENNESS,
    BlinkGate,
    GazeSample,
    eye_points,
    gaze_sample,
    head_pose,
    measure_eye,
)

FRAME = 1 / 30
# Face landmarker output recorded from MediaPipe's public sample photos.
FACES = json.loads((Path(__file__).parent / "fixtures" / "faces.json").read_text())["cases"]
LOOKING_AT_CAMERA = ("portrait", "business_person", "close_up")
PHOTOS = (*LOOKING_AT_CAMERA, "turned_right", "tilted_counterclockwise", "seen_from_below")


def recorded(name: str) -> GazeSample:
    face = FACES[name]
    return gaze_sample(face["landmarks"], face["matrix"], tuple(face["frame_size"]))


def degrees(sample: GazeSample) -> tuple[float, float, float]:
    return math.degrees(sample.yaw), math.degrees(sample.pitch), math.degrees(sample.roll)


def drawn_eye(
    iris: tuple[float, float] = (0.0, 0.0),
    opening: float = 0.3,
    tilt_deg: float = 0.0,
    frame_size: tuple[int, int] = (1280, 720),
) -> list[tuple[float, float]]:
    """Landmarks for a 100 px wide eye centred in the frame. `iris` is its
    offset in eye widths (right, down); `tilt_deg` turns the eye clockwise."""
    width, height = frame_size
    turn = math.radians(tilt_deg)

    def place(right: float, down: float) -> tuple[float, float]:
        x = (right * math.cos(turn) - down * math.sin(turn)) * 100
        y = (right * math.sin(turn) + down * math.cos(turn)) * 100
        return (width / 2 + x) / width, (height / 2 + y) / height

    eye = EYES[0]
    landmarks = [(0.0, 0.0)] * 478
    landmarks[eye.left] = place(-0.5, 0.0)
    landmarks[eye.right] = place(0.5, 0.0)
    landmarks[eye.iris] = place(*iris)
    landmarks[eye.upper] = place(0.0, -opening / 2)
    landmarks[eye.lower] = place(0.0, opening / 2)
    return landmarks


def rotation(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> list[list[float]]:
    """A facial transformation matrix for a head turned by the given angles
    (degrees, in GazeSample's sense), 50 cm in front of the camera."""
    a, b, c = math.radians(yaw), math.radians(pitch), math.radians(-roll)
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return [
        [ca * cc + sa * sb * sc, -ca * sc + sa * sb * cc, sa * cb, 0.0],
        [cb * sc, cb * cc, -sb, 0.0],
        [-sa * cc + ca * sb * sc, sa * sc + ca * sb * cc, ca * cb, -50.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def sample_with(openness: float, valid: bool = True) -> GazeSample:
    return GazeSample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0, openness, valid)


class MeasureEyeTest(unittest.TestCase):
    def measure(self, frame_size: tuple[int, int] = (1280, 720), **eye) -> tuple[float, float, float]:
        return measure_eye(drawn_eye(frame_size=frame_size, **eye), EYES[0], frame_size)

    def test_centred_iris_has_no_offset(self):
        along, across, opening = self.measure()
        self.assertAlmostEqual(along, 0.0)
        self.assertAlmostEqual(across, 0.0)
        self.assertAlmostEqual(opening, 0.3)

    def test_offsets_are_in_eye_widths_right_and_down(self):
        along, across, _ = self.measure(iris=(0.1, -0.05))
        self.assertAlmostEqual(along, 0.1)
        self.assertAlmostEqual(across, -0.05)

    def test_a_tilted_head_does_not_change_the_measurement(self):
        along, across, opening = self.measure(iris=(0.1, -0.05), tilt_deg=25.0)
        self.assertAlmostEqual(along, 0.1)
        self.assertAlmostEqual(across, -0.05)
        self.assertAlmostEqual(opening, 0.3)

    def test_frame_shape_does_not_change_the_measurement(self):
        for frame_size in ((1920, 1080), (640, 640), (480, 640)):
            along, across, opening = self.measure(frame_size, iris=(0.1, -0.05), tilt_deg=25.0)
            self.assertAlmostEqual(along, 0.1)
            self.assertAlmostEqual(across, -0.05)
            self.assertAlmostEqual(opening, 0.3)

    def test_collapsed_eye_measures_as_closed(self):
        landmarks = [(0.5, 0.5)] * 478
        self.assertEqual(measure_eye(landmarks, EYES[0], (1280, 720)), (0.0, 0.0, 0.0))


class HeadPoseTest(unittest.TestCase):
    def test_position_is_right_down_and_away_in_centimetres(self):
        matrix = rotation()
        matrix[0][3], matrix[1][3], matrix[2][3] = 2.0, 3.0, -50.0  # MediaPipe: x right, y up, z toward the camera
        self.assertEqual(head_pose(matrix), (0.0, 0.0, 0.0, 2.0, -3.0, 50.0))

    def test_each_angle_is_recovered_with_its_sign(self):
        for angles in ((20.0, 0.0, 0.0), (0.0, 15.0, 0.0), (0.0, 0.0, 10.0), (-12.0, -8.0, -25.0), (20.0, 15.0, 10.0)):
            yaw, pitch, roll, *_ = head_pose(rotation(*angles))
            for got, want in zip((yaw, pitch, roll), angles):
                self.assertAlmostEqual(math.degrees(got), want)

    def test_nose_direction_follows_the_signs(self):
        turned = rotation(yaw=20.0)
        self.assertGreater(turned[0][2], 0.0)  # nose toward image right
        nodding = rotation(pitch=15.0)
        self.assertLess(nodding[1][2], 0.0)  # nose toward image bottom (MediaPipe's y points up)


class RecordedFacesTest(unittest.TestCase):
    """The conventions, checked against what the landmarker really returned."""

    def test_every_fixture_is_a_full_mesh(self):
        for name, face in FACES.items():
            self.assertEqual(len(face["landmarks"]), 478, name)

    def test_first_eye_is_the_one_on_the_image_left(self):
        for name in PHOTOS:
            landmarks = FACES[name]["landmarks"]
            self.assertLess(landmarks[EYES[0].iris][0], landmarks[EYES[1].iris][0], name)

    def test_eye_points_are_where_their_names_say(self):
        for name in PHOTOS:
            landmarks = FACES[name]["landmarks"]
            for eye in EYES:
                self.assertLess(landmarks[eye.left][0], landmarks[eye.iris][0], name)
                self.assertLess(landmarks[eye.iris][0], landmarks[eye.right][0], name)
                self.assertLess(landmarks[eye.upper][1], landmarks[eye.lower][1], name)

    def test_inner_corners_face_each_other(self):
        for name in PHOTOS:
            landmarks = FACES[name]["landmarks"]
            self.assertLess(landmarks[EYES[0].right][0], landmarks[EYES[1].left][0], name)

    def test_eyes_looking_at_the_camera_are_centred_and_open(self):
        for name in LOOKING_AT_CAMERA:
            sample = recorded(name)
            self.assertLess(abs(sample.eye_x), 0.03, name)
            self.assertTrue(-0.12 < sample.eye_y < -0.04, name)  # the iris rides above the corner line
            self.assertTrue(0.2 < sample.openness < 0.45, name)
            self.assertTrue(sample.valid, name)

    def test_head_turned_toward_image_right_has_positive_yaw(self):
        sample = recorded("turned_right")
        self.assertGreater(degrees(sample)[0], 10.0)
        # The subject still looks at the viewer, so the eyes turn back the other way.
        self.assertLess(sample.eye_x, -0.03)

    def test_head_tilted_counterclockwise_has_negative_roll(self):
        self.assertAlmostEqual(degrees(recorded("tilted_counterclockwise"))[2], -26.0, delta=3.0)

    def test_face_seen_from_below_has_negative_pitch(self):
        self.assertLess(degrees(recorded("seen_from_below"))[1], -15.0)

    def test_moving_right_in_the_image_increases_x(self):
        base, moved = recorded("framed"), recorded("framed_right")
        self.assertAlmostEqual(moved.x - base.x, 11.0, delta=1.0)  # 200 px at this distance
        self.assertAlmostEqual(moved.y, base.y, delta=0.3)

    def test_moving_down_in_the_image_increases_y(self):
        base, moved = recorded("framed"), recorded("framed_down")
        self.assertAlmostEqual(moved.y - base.y, 5.5, delta=0.5)  # 100 px at this distance
        self.assertAlmostEqual(moved.x, base.x, delta=0.3)

    def test_a_larger_face_is_closer(self):
        base, closer = recorded("framed"), recorded("framed_closer")
        self.assertAlmostEqual(base.z / closer.z, 1.3, delta=0.05)

    def test_turning_the_image_clockwise_increases_roll_by_as_much(self):
        base, turned = recorded("framed"), recorded("framed_clockwise")
        self.assertAlmostEqual(degrees(turned)[2] - degrees(base)[2], 15.0, delta=1.0)

    def test_mirroring_flips_everything_sideways(self):
        base, mirrored = recorded("framed"), recorded("framed_mirrored")
        (yaw, pitch, roll), (m_yaw, m_pitch, m_roll) = degrees(base), degrees(mirrored)
        self.assertAlmostEqual(m_yaw, -yaw, delta=1.5)
        self.assertAlmostEqual(m_roll, -roll, delta=1.5)
        self.assertAlmostEqual(m_pitch, pitch, delta=1.5)
        self.assertAlmostEqual(mirrored.x, -base.x, delta=0.3)
        self.assertAlmostEqual(mirrored.eye_x, -base.eye_x, delta=0.01)
        self.assertAlmostEqual(mirrored.eye_y, base.eye_y, delta=0.01)

    def test_irises_moved_toward_image_right_increase_eye_x(self):
        base, moved = recorded("framed"), recorded("framed_irises_right")
        self.assertGreater(moved.eye_x - base.eye_x, 0.02)  # the warp moved them 0.057 eye widths

    def test_irises_moved_toward_image_bottom_increase_eye_y(self):
        base, moved = recorded("framed"), recorded("framed_irises_down")
        self.assertGreater(moved.eye_y - base.eye_y, 0.015)  # the warp moved them 0.038 eye widths

    def test_eye_points_are_the_landmarks_of_each_eye(self):
        landmarks = FACES["portrait"]["landmarks"]
        first, second = eye_points(landmarks)
        self.assertEqual(first.iris, tuple(landmarks[468]))
        self.assertEqual((first.left, first.right), (tuple(landmarks[33]), tuple(landmarks[133])))
        self.assertEqual((second.upper, second.lower), (tuple(landmarks[386]), tuple(landmarks[374])))


class ValidityTest(unittest.TestCase):
    def with_lids_closed(self, eyes) -> GazeSample:
        face = FACES["business_person"]
        landmarks = [tuple(point) for point in face["landmarks"]]
        for eye in eyes:
            landmarks[eye.upper] = landmarks[eye.lower]
        return gaze_sample(landmarks, face["matrix"], tuple(face["frame_size"]))

    def test_closed_eyes_are_invalid(self):
        sample = self.with_lids_closed(EYES)
        self.assertLess(sample.openness, MIN_OPENNESS)
        self.assertFalse(sample.valid)

    def test_one_closed_eye_is_invalid(self):
        sample = self.with_lids_closed(EYES[:1])
        self.assertGreater(sample.openness, MIN_OPENNESS)  # the mean still looks open
        self.assertFalse(sample.valid)


class BlinkGateTest(unittest.TestCase):
    def run_gate(self, openings: list[float]) -> list[bool]:
        gate = BlinkGate()
        return [gate(sample_with(o, valid=o >= MIN_OPENNESS), i * FRAME).valid for i, o in enumerate(openings)]

    def test_steady_eyes_stay_valid(self):
        self.assertTrue(all(self.run_gate([0.28, 0.27, 0.29, 0.28] * 10)))

    def test_blink_is_invalid_until_shortly_after_the_eyes_reopen(self):
        valid = self.run_gate([0.28] * 10 + [0.05] * 4 + [0.28] * 10)
        self.assertTrue(all(valid[:10]))
        self.assertFalse(any(valid[10:14]))
        self.assertFalse(any(valid[14:16]))  # lids still settling
        self.assertTrue(all(valid[18:]))

    def test_half_closed_lids_count_as_a_blink(self):
        valid = self.run_gate([0.28] * 10 + [0.15] * 3 + [0.28] * 10)
        self.assertGreater(0.15, MIN_OPENNESS)  # only the drop gives it away
        self.assertFalse(any(valid[10:13]))
        self.assertTrue(all(valid[18:]))

    def test_eyes_narrowing_slowly_stay_valid(self):
        looking_down = [0.28 - 0.10 * i / 30 for i in range(30)] + [0.18] * 30
        self.assertTrue(all(self.run_gate(looking_down)))

    def test_eyes_that_stay_narrower_become_valid_again(self):
        valid = self.run_gate([0.28] * 10 + [0.15] * 60)
        self.assertFalse(valid[10])
        self.assertTrue(all(valid[40:]))

    def test_invalid_samples_pass_through_unchanged(self):
        gate = BlinkGate()
        sample = sample_with(0.05, valid=False)
        self.assertIs(gate(sample, 0.0), sample)


if __name__ == "__main__":
    unittest.main()
