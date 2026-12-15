"""CPU media/lifecycle checks with a deterministic matte. No model, network or Docker socket."""
import json
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import worker


def run(*args):
    return subprocess.check_output([str(a) for a in args])


def tracks(path):
    return json.loads(run("ffprobe", "-v", "error", "-of", "json", "-show_packets",
                          "-show_streams", path))


def packets(info, kind):
    stream = next(s for s in info["streams"] if s["codec_type"] == kind)
    unit = Fraction(stream["time_base"])
    return [(p["pts"] * unit, p.get("duration", stream["duration_ts"] + stream["start_pts"] - p["pts"]) * unit) for p in info["packets"]
            if p["stream_index"] == stream["index"]]


class Matte:
    calls = 0

    def __init__(self):
        self.step = 0

    def predict_foreground(self, frame):
        self.step += 1
        Matte.calls += 1
        alpha = np.zeros(frame.shape[:2], np.float32)
        alpha[:, :frame.shape[1] // 2] = 1
        return np.zeros_like(frame), alpha

    def save(self, path):
        path.write_text(str(self.step))

    def restore(self, path):
        self.step = int(path.read_text())


class StudioTests(unittest.TestCase):
    def test_zoom_only_changes_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            background = Path(tmp) / "studio.png"
            strip = np.zeros((80, 120, 3), np.uint8)
            strip[:, 45:75] = [200, 120, 80]
            Image.fromarray(strip).save(background)
            face = np.full_like(strip, [160, 110, 70])
            mask = np.zeros((80, 120), np.float32)
            mask[30:50, 50:70] = 1
            for scale, expected_width in [(1.0, 30), (1.5, 45), (2, 60)]:
                plate = worker.studio_plate(background, (120, 80), scale)
                rendered = worker.composite(face, strip, mask, plate, "neutral")
                self.assertAlmostEqual(int((rendered[10, :, 0] > 100).sum()), expected_width, delta=1)
                np.testing.assert_array_equal(rendered[mask == 1], face[mask == 1])

    def test_resumed_match_and_legacy_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, bg = root / "source.mp4", root / "background.png"
            run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=96x64:r=8:d=1",
                "-c:v", "libx264", "-bf", "0", path)
            Image.new("RGB", (96, 64), (185, 155, 132)).save(bg)
            for legacy in (False, True):
                job = root / ("legacy" if legacy else "new")
                job.mkdir()
                spec = {"model": worker.MODEL, "grade": "neutral", "video": str(path),
                        "background": str(bg), "job_dir": str(job), "out": "job/out"}
                class PauseAtThree(Matte):
                    def predict_foreground(self, rgb):
                        result = super().predict_foreground(rgb)
                        if self.step == 3:
                            (job / "PAUSE").touch()
                        return result
                import matching
                with patch("matching.StudioMatcher", wraps=matching.StudioMatcher) as matcher:
                    initial = {**spec, "lighting_match": "off"} if legacy else spec
                    self.assertEqual(worker.render(initial, PauseAtThree)["state"], "paused")
                    (job / "PAUSE").unlink()
                    manifest = job / "ckpt" / "studio" / "manifest.json"
                    if legacy:
                        state = json.loads(manifest.read_text())
                        state["identity"].update(version=1)
                        del state["identity"]["lighting_match"], state["identity"]["background_scale"]
                        manifest.write_text(json.dumps(state))
                    with self.assertRaisesRegex(ValueError, "checkpoint"):
                        worker.render({**spec, "background_scale": 1.5}, Matte)
                    self.assertEqual(worker.render(spec, Matte)["state"], "succeeded")
                    if legacy:
                        matcher.assert_not_called()
                    else:
                        self.assertEqual(matcher.call_count, 2)
                        a, b = matcher.call_args_list
                        np.testing.assert_array_equal(a.args[1], b.args[1])

    def test_camera_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            source = job / "source.mp4"
            rotated = job / "portrait.mp4"
            bg = job / "blue.png"
            Image.new("RGB", (50, 64), (0, 0, 255)).save(bg)
            # VFR: frames 5 and 6 fall 250 ms apart. The interviewer audio starts on its own clock.
            run("ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=red:s=96x64:r=8:d=1",
                "-itsoffset", "0.25", "-f", "lavfi", "-i", "sine=d=1", "-vf",
                "setpts=PTS+if(gte(N\\,5)\\,1\\,0)", "-fps_mode", "passthrough",
                "-c:v", "libx264", "-bf", "0", "-c:a", "aac", source)
            run("ffmpeg", "-v", "error", "-display_rotation:v:0", "90", "-i", source, "-map", "0",
                "-c", "copy", "-output_ts_offset", "0.375", rotated)
            spec = {"model": worker.MODEL, "grade": "neutral", "video": str(rotated), "background": str(bg),
                    "job_dir": str(job), "out": "job/out"}
            class PauseAtThree(Matte):
                def predict_foreground(self, rgb):
                    result = super().predict_foreground(rgb)
                    if self.step == 3:
                        (job / "PAUSE").touch()
                    return result
            Matte.calls = 0
            self.assertEqual(worker.render(spec, PauseAtThree)["state"], "paused")
            self.assertFalse((job / "out" / "studio.mp4").exists())
            (job / "PAUSE").unlink()
            self.assertEqual(worker.render(spec, Matte),
                             {"state": "succeeded", "outputs": ["job/out/studio.mp4"]})
            self.assertEqual(Matte.calls, 8)
            final = job / "out" / "studio.mp4"
            before, after = tracks(rotated), tracks(final)
            self.assertEqual(packets(before, "video"), packets(after, "video"))
            self.assertEqual(packets(before, "audio"), packets(after, "audio"))
            for name in [rotated, final]:
                audio_hash = run("ffmpeg", "-v", "error", "-i", name, "-map", "0:a", "-c", "copy",
                                 "-f", "hash", "-")
                if name == rotated:
                    original_audio_hash = audio_hash
                else:
                    self.assertEqual(original_audio_hash, audio_hash)
            dimensions = after["streams"][0]
            self.assertEqual((dimensions["width"], dimensions["height"]), (64, 96))
            rgb = np.frombuffer(run("ffmpeg", "-v", "error", "-i", final, "-frames:v", "1",
                                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-"), np.uint8).reshape(96, 64, 3)
            self.assertGreater(int(rgb[48, 9, 0]), 230)
            self.assertGreater(int(rgb[48, 50, 2]), 230)

    def test_grade_and_translucent_hair(self):
        # RVM's decontaminated colour is useful on wisps. Opaque skin must be sourced from the phone.
        plate = Image.new("RGB", (3, 1), (20, 60, 100))
        rgb = np.full((1, 3, 3), [160, 110, 70], np.uint8)
        estimate = np.full_like(rgb, [70, 80, 90])
        alpha = np.array([[0, .5, 1]], np.float32)
        neutral = worker.composite(rgb, estimate, alpha, plate, "neutral")
        np.testing.assert_array_equal(neutral[0, 0], [20, 60, 100])
        np.testing.assert_array_equal(neutral[0, 2], rgb[0, 2])
        self.assertLess(int(neutral[0, 1, 0]), 60)
        warm = worker.composite(rgb, estimate, alpha, plate, "warm")
        cool = worker.composite(rgb, estimate, alpha, plate, "cool")
        self.assertGreater(int(warm[0, 2, 0]), int(neutral[0, 2, 0]))
        self.assertGreater(int(cool[0, 2, 2]), int(neutral[0, 2, 2]))

    def test_truncated_recording_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            path = job / "broken.mp4"
            bg = job / "blue.png"
            Image.new("RGB", (64, 48), "blue").save(bg)
            run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=96x64:r=20:d=2",
                "-c:v", "libx264", "-bf", "0", "-movflags", "+faststart", path)
            with path.open("r+b") as stream:
                stream.truncate(path.stat().st_size * 3 // 4)
            spec = {"model": worker.MODEL, "grade": "neutral", "video": str(path), "background": str(bg),
                    "job_dir": str(job), "out": "job/out"}
            with self.assertRaises(Exception):
                worker.render(spec, Matte)
            self.assertFalse((job / "out" / "studio.mp4").exists())

    def test_pq_phone_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hdr.mp4"
            run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=96x64:r=1:d=1",
                "-vf", "format=yuv420p10le", "-c:v", "libx265", "-x265-params", "pools=1:log-level=error",
                "-colorspace", "bt2020nc", "-color_trc", "smpte2084", "-color_primaries", "bt2020", path)
            video, _ = worker.probe(path)
            with worker.decoded(path, video) as frames:
                rgb = next(frames).to_ndarray(format="rgb24")
                self.assertEqual(rgb.shape, (64, 96, 3))
                self.assertGreater(rgb.mean(), 10)
                self.assertLess(rgb.mean(), 254)


if __name__ == "__main__":
    unittest.main()
