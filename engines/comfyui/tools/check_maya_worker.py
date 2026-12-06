"""CPU-only checks for Maya's reference-voice adapter and durable resume."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave


WORKER = Path(__file__).resolve().parents[1] / "maya" / "worker.py"
spec = importlib.util.spec_from_file_location("maya_worker", WORKER)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
worker_render = worker.render


class MayaWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.job = Path(tmp) / "job_0000000000000000"
        (self.job / "in").mkdir(parents=True)
        self.reference = self.job / "in" / "voice.wav"
        self.reference.write_bytes(b"reference contents for checkpoint identity")
        self.request = {"cmd": "synth", "job_dir": str(self.job), "out": f"{self.job.name}/out",
                        "voice": str(self.reference), "voice_text": "नमस्ते।", "text": "आज हम गणित पढ़ेंगे।",
                        "seed": 10, "run_id": "attempt1"}
        class LibsndfileError(Exception):
            pass

        self.audio_info = Mock(return_value=SimpleNamespace(frames=48_000, samplerate=24_000))
        self.enterContext(patch.dict(sys.modules, {"soundfile": SimpleNamespace(info=self.audio_info,
                                                                                LibsndfileError=LibsndfileError)}))
        self.fake_render = self.enterContext(patch.object(worker, "render", side_effect=self.render))

    @staticmethod
    def render(job_dir, reference, options, wav):
        wav.writeframesraw(b"\x00\x01" * 2400)

    def test_completed_take_survives_pause_and_resume(self):
        marker = self.job / "PAUSE"

        def pause_after_inference(*args):
            self.render(*args)
            marker.touch()

        self.fake_render.side_effect = pause_after_inference
        with self.assertRaises(worker.PauseRequested):
            worker.synth(self.request)
        self.assertTrue((self.job / "ckpt/maya/speech.wav").is_file())
        self.assertFalse((self.job / "out/speech.wav").exists())
        marker.unlink()
        reply = worker.synth({**self.request, "run_id": "attempt2"})
        self.assertEqual(reply, {"state": "succeeded", "outputs": [f"{self.job.name}/out/speech.wav"],
                                 "duration_s": 0.1})
        self.fake_render.assert_called_once()
        with wave.open(str(self.job / "out/speech.wav"), "rb") as wav:
            self.assertEqual((wav.getframerate(), wav.getsampwidth(), wav.getnchannels()), (24000, 2, 1))
            self.assertEqual(wav.getnframes(), 2400)
        self.assertEqual(worker.synth({**self.request, "run_id": "attempt3"}), reply)

    def test_resume_refuses_changed_settings_or_reference(self):
        worker.synth(self.request)
        with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
            worker.synth({**self.request, "text": "एक और वाक्य।"})
        self.reference.write_bytes(b"replacement reference")
        with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
            worker.synth(self.request)
        self.fake_render.assert_called_once()

    def test_reference_limit_and_interrupted_worker(self):
        self.audio_info.return_value.frames = 30 * 24_000 + 1
        with self.assertRaisesRegex(ValueError, "at most 30 seconds"):
            worker.synth(self.request)
        self.fake_render.assert_not_called()
        self.audio_info.return_value.frames -= 1
        self.fake_render.side_effect = RuntimeError("fault during synthesis")
        with self.assertRaisesRegex(RuntimeError, "fault during synthesis"):
            worker.synth(self.request)
        self.assertFalse((self.job / "ckpt/maya/speech.wav").exists())
        self.assertFalse((self.job / "ckpt/maya/speech.tmp").exists())
        self.fake_render.side_effect = self.render
        self.assertEqual(worker.synth(self.request)["state"], "succeeded")

    def test_upstream_reference_and_stops(self):
        tts = Mock()
        tts.register_voice.return_value = "reference"

        def stream(text, *, info, **options):
            self.assertEqual(text, "आज हम गणित पढ़ेंगे।")
            self.assertEqual(options, {"lang": "hi", "voice": "reference", "normalize": True,
                                       "seed": 10, "top_p": 0.9})
            info["stops"] = [{"reason": "cap_guard"}]
            yield Mock(**{"astype.return_value.tobytes.return_value": b"\x00\x01"})

        tts.stream = stream
        # Restore the real GPU-facing call and substitute the model itself.
        with patch.object(worker, "render", worker_render), patch.object(worker, "load_model", return_value=tts):
            with self.assertRaisesRegex(ValueError, "cap_guard"):
                worker.synth({**self.request, "voice_lang": "en", "top_p": 0.9})
        tts.register_voice.assert_called_once_with("reference", ref_audio=self.reference, ref_text="नमस्ते।",
                                                  lang="en", mode="icl_spk")
        tts.close.assert_called_once()
        self.assertFalse((self.job / "ckpt/maya/speech.wav").exists())

    def test_protocol_handles_pause_before_loading(self):
        (self.job / "PAUSE").touch()
        run = subprocess.run([sys.executable, str(WORKER)], input=json.dumps(self.request) + "\n",
                             text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(run.stdout), {"state": "paused"})


if __name__ == "__main__":
    unittest.main()
