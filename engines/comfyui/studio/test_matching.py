"""CPU checks for the photograph-preserving SDR match, independent of RVM."""
import unittest

import numpy as np
from PIL import Image

from matching import StudioMatcher


SIZE = (128, 72)


def matched(plate, rgb, source=None, alpha=None):
    if alpha is None:
        alpha = np.ones((rgb.height, rgb.width), dtype=np.float32)
    return np.asarray(StudioMatcher(plate, source).apply(rgb, alpha)).astype(int)


class MatchingTests(unittest.TestCase):
    def test_neutral_reference_preserves_rgb_texture(self):
        rng = np.random.default_rng(7)
        source = rng.integers(0, 256, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
        plate = Image.new("RGB", SIZE, (128, 128, 128))
        result = matched(plate, Image.fromarray(source), plate)
        self.assertLessEqual(np.max(np.abs(result - source)), 1)

    def test_local_direction_follows_plate_in_both_orientations(self):
        plate = Image.new("RGB", SIZE, (178, 156, 130))
        plate.paste((129, 153, 181), (SIZE[0] // 2, 0, *SIZE))
        shirt = Image.new("RGB", SIZE, (120, 120, 120))
        alpha = np.zeros((SIZE[1], SIZE[0]), np.float32)
        alpha[8:64, 16:112] = 1
        result = matched(plate, shirt, alpha=alpha)
        left, right = result[36, 24], result[36, 104]
        self.assertGreater(left[0], left[2] + 5)
        self.assertGreater(right[2], right[0] + 5)
        flipped = plate.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mirror = matched(flipped, shirt, alpha=alpha[:, ::-1])
        self.assertLessEqual(np.max(np.abs(result - mirror[:, ::-1])), 2)

    def test_dim_and_bright_plates_keep_black_and_speculars(self):
        ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (8, 1, 3))
        im = Image.fromarray(ramp)
        dim = matched(Image.new("RGB", im.size, (35, 35, 35)), im)
        bright = matched(Image.new("RGB", im.size, (215, 215, 215)), im)
        self.assertGreater(bright[0, 150, 0], dim[0, 150, 0] + 8)
        for result in (dim, bright):
            np.testing.assert_array_equal(result[:, 0], 0)
            np.testing.assert_array_equal(result[:, -1], 255)
            self.assertTrue(np.all(np.diff(result[0, :, 0]) >= 0))
            self.assertGreater(result[0, 163, 0] - result[0, 159, 0], 1)

    def test_uniform_saturated_wall_is_poor_illuminant_evidence(self):
        gray = Image.new("RGB", SIZE, (120, 120, 120))
        for color in ((0, 0, 255), (0, 255, 20), (255, 0, 64)):
            result = matched(Image.new("RGB", SIZE, color), gray)
            self.assertLessEqual(np.max(np.ptp(result, axis=2)), 1)

    def test_daylight_bounce_retains_skin_and_burgundy_pigment(self):
        camera = Image.new("RGB", SIZE, (149, 142, 136))
        blue_daylight = Image.new("RGB", SIZE, (122, 160, 190))
        for pixel in [(117, 90, 73), (184, 157, 144), (151, 94, 129)]:
            corrected = matched(blue_daylight, Image.new("RGB", SIZE, pixel), camera)[20, 40]
            old_warmth = pixel[0] - pixel[2]
            new_warmth = corrected[0] - corrected[2]
            self.assertGreater(new_warmth, .70 * old_warmth)
            self.assertLess(new_warmth, old_warmth)
            self.assertGreater(corrected[0] - corrected[1], .72 * (pixel[0] - pixel[1]))

    def test_camera_already_under_warm_light_needs_less_shift(self):
        warm = Image.new("RGB", SIZE, (170, 150, 129))
        face = Image.new("RGB", SIZE, (150, 115, 90))
        daylight = matched(warm, face)
        already_warm = matched(warm, face, source=warm)
        start = np.array(face.getpixel((0, 0)))
        self.assertLess(np.linalg.norm(already_warm[30, 40] - start),
                        .75 * np.linalg.norm(daylight[30, 40] - start))

    def test_mask_noise_and_prior_frames_do_not_pump_the_grade(self):
        plate = Image.new("RGB", SIZE, (160, 143, 126))
        plate.paste((148, 156, 167), (SIZE[0] // 2, 0, *SIZE))
        subject = Image.new("RGB", SIZE, (150, 112, 78))
        alpha = np.zeros((SIZE[1], SIZE[0]), np.float32)
        alpha[9:64, 40:100] = 1
        matcher = StudioMatcher(plate)
        first = np.asarray(matcher.apply(subject, alpha)).astype(int)
        jitter = alpha.copy()
        jitter[:, 39:41] = .15
        after = np.asarray(matcher.apply(subject, jitter)).astype(int)
        self.assertLessEqual(np.max(np.abs(after - first)), 1)
        np.testing.assert_array_equal(matcher.apply(subject, alpha), first)


if __name__ == "__main__":
    unittest.main()
