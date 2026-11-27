"""CPU-only speaker-similarity checks inside the built image. No weights, network, GPU or Docker socket.

- the worker's Fbank -> sentence norm -> ECAPA path equals SpeechBrain's own EncoderClassifier.encode_batch
  (same randomly initialised modules), so the pinned weights see upstream's preprocessing;
- real decoding/resampling of a 44.1 kHz stereo WAV, and the length/NaN guards;
- the adapter stops the per-job worker before publishing the job's terminal state.
"""
import asyncio
import importlib.util
from pathlib import Path
import tempfile
import unittest


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter = load("spk_adapter_check", "/opt/adapter/server.py")
worker = load("spk_worker_check", "/opt/spk/worker.py")


class Parity(unittest.TestCase):
    def test_embedding_path_matches_speechbrain_encoder(self):
        import torch
        from speechbrain.inference.classifiers import EncoderClassifier
        torch.manual_seed(0)
        mods = worker.build_modules(worker.new_ecapa(), "cpu")
        worker._model = mods
        try:
            ref = EncoderClassifier(modules={"compute_features": mods["features"], "mean_var_norm": mods["norm"],
                                             "embedding_model": mods["ecapa"]}, hparams={}, run_opts={"device": "cpu"})
            waves = [torch.randn(16000 * 3) * .1 for _ in range(3)]
            expected = ref.encode_batch(torch.stack(waves)).squeeze(1)
            actual = torch.tensor(worker.embed(waves, {}))
            self.assertEqual(tuple(actual.shape), (3, 192))
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            state = worker.new_ecapa().state_dict()
            self.assertEqual(set(state), set(mods["ecapa"].state_dict()))
        finally:
            worker._model = None


class Audio(unittest.TestCase):
    def test_decode_resamples_downmixes_and_guards(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "take.wav"
            tone = (np.sin(np.arange(44100 * 2, dtype=np.float32) * .05) * .3)
            sf.write(path, np.stack([tone, tone], axis=1), 44100, subtype="PCM_16")
            wav = worker.decode_audio(str(path), 10)
            self.assertEqual(len(wav), 32000)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                worker.decode_audio(str(path), 1)
            sf.write(path, np.array([np.nan] * 16000, dtype=np.float32), 16000, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                worker.decode_audio(str(path), 10)
            path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEinvalid")
            with self.assertRaisesRegex(ValueError, "decoded"):
                worker.decode_audio(str(path), 10)


class Lifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_oneshot_worker_exits_before_terminal_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = adapter.JOBS
            adapter.JOBS = Path(tmp)
            job = "job_0000000000000001"
            (Path(tmp) / job).mkdir()
            calls = []

            class OneShot:
                name = "ECAPA speaker"
                async def synth(self, spec):
                    return {"state": "succeeded", "outputs": []}
                async def stop(self):
                    calls.append(adapter.RUNS[job]["final"])
            try:
                fake = OneShot()
                adapter.ONESHOT = (fake,)
                adapter.RUNS[job] = {"cancel": False, "final": None}
                await adapter._run_speech(job, {}, fake)
                self.assertEqual(calls, [None])            # stopped while the job was still not final
                self.assertEqual(adapter.RUNS[job]["final"]["state"], "succeeded")
            finally:
                adapter.JOBS = old
                adapter.RUNS.clear()


if __name__ == "__main__":
    unittest.main()
