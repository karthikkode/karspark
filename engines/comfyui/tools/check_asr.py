"""CPU-only adapter/ASR lifecycle checks. Does not import the model, load weights or use a GPU/socket."""
import asyncio
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter = load("asr_adapter_check", "/opt/adapter/server.py")
worker = load("asr_worker_check", "/opt/asr/worker.py")


class Lifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.job = "job_0000000000000001"
        (self.root / self.job).mkdir()
        self.old_jobs = adapter.JOBS
        adapter.JOBS = self.root
        adapter.RUNS.clear()

    def tearDown(self):
        adapter.JOBS = self.old_jobs
        adapter.RUNS.clear()
        self.tmp.cleanup()

    async def test_protocol_failure_stops_worker_before_terminal_publication(self):
        adapter.RUNS[self.job] = {"cancel": False, "final": None}
        calls = []
        class Broken:
            name = "test worker"
            async def synth(self, spec):
                raise ValueError("broken protocol")
            async def stop(self):
                self_case.assertIsNone(adapter.RUNS[job]["final"])
                calls.append("stopped")
        self_case, job = self, self.job
        await adapter._run_speech(self.job, {}, Broken())
        self.assertEqual(calls, ["stopped"])
        self.assertEqual(adapter.RUNS[self.job]["final"]["state"], "failed")

    async def test_unconfirmed_stop_reports_lost_for_core_reservation_recovery(self):
        adapter.RUNS[self.job] = {"cancel": False, "final": None}
        class Broken:
            name = "test worker"
            async def synth(self, spec):
                raise ValueError("broken protocol")
            async def stop(self):
                raise RuntimeError("cannot stop")
        await adapter._run_speech(self.job, {}, Broken())
        self.assertEqual(adapter.RUNS[self.job]["final"]["state"], "lost")

    async def test_cancel_supersedes_worker_pause_and_clears_pause_file(self):
        adapter.RUNS[self.job] = {"cancel": True, "final": None}
        (self.root / self.job / "PAUSE").touch()
        class Paused:
            async def synth(self, spec):
                return {"state": "paused"}
        await adapter._run_speech(self.job, {}, Paused())
        self.assertEqual(adapter.RUNS[self.job]["final"]["state"], "cancelled")
        self.assertFalse((self.root / self.job / "PAUSE").exists())

    async def test_force_kill_is_awaited_before_clearing_process(self):
        calls = []
        class Process:
            returncode = None
            def terminate(self):
                calls.append("terminate")
            def kill(self):
                calls.append("kill")
            async def wait(self):
                calls.append("wait after kill")
                self.returncode = -9
                return -9
        async def wait_for(coro, timeout):
            if timeout == 30:
                coro.close()
                raise asyncio.TimeoutError()
            return await coro
        child = adapter.Speech()
        child.proc = Process()
        with patch.object(adapter.asyncio, "wait_for", wait_for):
            await child.stop()
        self.assertEqual(calls, ["terminate", "kill", "wait after kill"])
        self.assertIsNone(child.proc)

    async def test_free_refuses_live_work(self):
        adapter.RUNS[self.job] = {"speech": True, "final": None}
        response = await adapter.free(None)
        self.assertEqual(response.status, 409)


class Audio(unittest.TestCase):
    def test_real_decode_and_empty_audio_rejection(self):
        from array import array
        import wave
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(8000)
                w.writeframes(array("h", [1000, 1000] * 8000).tobytes())
            self.assertEqual(len(worker.decode_audio(path)), 16000)
            path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEinvalid")
            with self.assertRaisesRegex(ValueError, "invalid or empty"):
                worker.decode_audio(path)

    def test_preprocessing_matches_upstream_and_rejects_overlong_or_nan(self):
        import numpy as np
        import soundfile as sf
        import torch
        import sys
        sys.path.insert(0, "/opt/asr/upstream")
        from feature_extraction_indic_canary import IndicCanaryFeatureExtractor
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.wav"
            source = np.sin(np.arange(24001, dtype=np.float32) * .01) * .2
            sf.write(path, source, 24000, subtype="FLOAT")
            expected = IndicCanaryFeatureExtractor().resample(torch.from_numpy(source), 24000).numpy()
            actual = np.asarray(worker.decode_audio(path))
            np.testing.assert_array_equal(actual, expected)
            with patch.object(worker, "MAX_SECONDS", 1), self.assertRaisesRegex(ValueError, "exceeds"):
                worker.decode_audio(path)
            sf.write(path, np.array([np.nan] * 16000, dtype=np.float32), 16000, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                worker.decode_audio(path)

    def test_chunk_boundaries_match_audited_upstream(self):
        import torch
        import sys
        sys.path.insert(0, "/opt/asr/upstream")
        from long_form import split_on_silence
        for pcm in (torch.zeros(65 * 16000), torch.ones(65 * 16000) * .2,
                    torch.cat([torch.ones(24 * 16000) * .2, torch.zeros(16000), torch.ones(40 * 16000) * .2])):
            expected = split_on_silence(pcm)
            actual = worker.plan_chunks(pcm.numpy())
            self.assertEqual([(x["start_sample"], x["end_sample"]) for x in actual], expected)


if __name__ == "__main__":
    unittest.main()
