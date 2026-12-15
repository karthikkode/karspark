"""Compare resumed and uninterrupted XL Base sampling on CPU with fixed artificial model outputs."""
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from diffusers import AceStepPipeline, FlowMatchEulerDiscreteScheduler
from transformers import Qwen3Model  # build also verifies the deployed text encoder can be imported

import worker


class Condition:
    silence_latent = torch.zeros(1, 60, 4)
    null_condition_emb = torch.zeros(1, 1, 4)

    def __call__(self, **kwargs):
        return torch.ones(1, 2, 4), None


class Transformer:
    config = SimpleNamespace(audio_acoustic_hidden_dim=4)
    dtype = torch.float32

    def __call__(self, hidden_states, timestep, encoder_hidden_states, **kwargs):
        direction = hidden_states.flip(1) * 0.23 + timestep[:, None, None]
        return (hidden_states * 0.4 + direction * encoder_hidden_states[:, :1],)


class TestPipeline(AceStepPipeline):
    """Use the production scheduler, guidance, callbacks, sampling and resume logic."""
    _execution_device = torch.device("cpu")
    is_turbo = False
    latents_per_second = 2

    def __init__(self):
        self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1, shift=1.0)
        self.condition_encoder = Condition()
        self.transformer = Transformer()
        self.set_progress_bar_config(disable=True)

    def encode_prompt(self, **kwargs):
        return None, None, None, None


class MusicTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_and_advances(self):
        for pause_after in (1, 4, 8):
            with self.subTest(step=pause_after), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "state.safetensors"
                args = dict(prompt="pulse", num_inference_steps=8, audio_duration=3,
                            guidance_scale=7.0, output_type="latent",
                            callback_on_step_end_tensor_inputs=["latents", "apg_momentum"])
                def render(**extra):
                    return TestPipeline()(**args, generator=torch.Generator().manual_seed(42), **extra).audios

                expected = render()
                def pause(pipe, index, timestep, tensors):
                    if index + 1 == pause_after:
                        worker.checkpoint(path, "test", index + 1, tensors)
                        raise worker.Paused()
                with self.assertRaises(worker.Paused):
                    render(callback_on_step_end=pause)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    worker.restore(path, "different settings")
                step, latents, momentum = worker.restore(path, "test")
                seen = []
                got = render(latents=latents, resume_apg=momentum, resume_step=step,
                             callback_on_step_end=lambda p, i, t, batch: seen.append(i + 1))
                self.assertEqual(seen, list(range(pause_after + 1, 9)))
                torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_wav_trims_and_rejects_unusable_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "music.wav"
            audio = np.array([[.1, .2, .3], [-.1, -.2, -.3]])
            worker.write_wav(wav, audio, 2)
            with wave.open(str(wav)) as saved:
                self.assertEqual((saved.getframerate(), saved.getnchannels(), saved.getnframes()), (48000, 2, 2))
            for bad in (np.zeros((2, 3)), np.full((2, 3), np.nan), np.zeros((2, 1))):
                with self.assertRaises(ValueError):
                    worker.write_wav(wav, bad, 2)
