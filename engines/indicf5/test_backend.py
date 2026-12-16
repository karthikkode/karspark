"""CPU checks for the isolated IndicF5 worker, with optional read-only model mounts."""
import sys
import unittest

import torch
from torch import nn

from backend import BASE, HOP, RANK, TARGETS, Backend, CFM, DiT, LoRAProjection, _inject


class FakeDecoder:
    def decode(self, features):
        return features[:, 0].repeat_interleave(HOP, dim=-1)


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(37)

    def test_projection_zero_initialization_and_bypass(self):
        layer = LoRAProjection(nn.Linear(64, 128))
        x = torch.randn(2, 31, 64)
        before = layer.base(x)
        self.assertTrue(torch.equal(layer(x), before))
        layer(x).sum().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertGreater(layer.lora_B.weight.grad.abs().sum(), 0)
        with torch.no_grad():
            layer.lora_B.weight.fill_(0.25)
        self.assertFalse(torch.equal(layer(x), before))
        layer.enabled = False
        self.assertTrue(torch.equal(layer(x), before))

    def test_synthetic_train_and_sample(self):
        # Exercise the actual CFM, text tokenizer and RoPE before mounting a checkpoint.
        backend = Backend.__new__(Backend)
        backend.device = torch.device("cpu")
        backend.model = CFM(
            DiT(dim=64, depth=1, heads=1, ff_mult=2, text_dim=32, conv_layers=1, text_num_embeds=4),
            vocab_char_map={" ": 0, ".": 1, "అ": 2, "క": 3},
        ).requires_grad_(False)
        backend.projections = _inject(backend.model)
        backend.vocoder = FakeDecoder()
        backend._mel = lambda pcm: torch.ones(1, 100, 1 + pcm.shape[1] // HOP)
        pcm = torch.full((HOP * 24,), 0.1)
        mels = [backend.mel(pcm), backend.mel(pcm[:-HOP])]
        texts = ["అక", "క"]
        with self.assertRaises(ValueError):
            backend.loss(mels, ["అ", "\u200c"])
        with self.assertRaises(ValueError):
            backend.loss(mels, ["అ" * 26, "క"])
        loss = backend.loss(mels, texts)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(len(backend.adapters()), 12)
        for param in backend.adapters().values():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        rng = torch.get_rng_state()
        generated = backend.synthesize(pcm, *texts, seed=42)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(generated.shape, (HOP * 9,))
        backend.set_enabled(False)
        self.assertTrue(torch.equal(backend.synthesize(pcm, *texts, seed=42), generated))
        with self.assertRaises(ValueError):
            backend.loss(mels, texts)

    @unittest.skipUnless((BASE / "model.safetensors").is_file(), "model mount unavailable")
    def test_pinned_checkpoint(self):
        backend = Backend(device="cpu")
        params = backend.adapters()
        self.assertEqual(set(params), {
            f"transformer.transformer_blocks.{i}.{target}.lora_{part}.weight"
            for i in range(22) for target in TARGETS for part in ("A", "B")
        })
        self.assertEqual(sum(p.numel() for p in params.values()), 10_092_544)
        self.assertTrue(all(RANK in p.shape for p in params.values()))
        self.assertFalse(any(p.requires_grad for p in backend.vocoder.parameters()))
        self.assertTrue(all(torch.count_nonzero(p) == 0 for k, p in params.items() if ".lora_B." in k))
        pcm = torch.sin(torch.arange(8192) * 0.075) * 0.12
        mel = backend.mel(pcm)
        self.assertEqual(mel.shape, (33, 100))
        reference = backend.model.mel_spec(pcm.unsqueeze(0))[0].T
        torch.testing.assert_close(mel, reference, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(backend.vocoder.decode(mel.T[None])).all())
        loss = backend.loss([mel, mel[:-2]], ["తెలుగు", "మాట"])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values()))
        self.assertGreater(sum(p.grad.abs().sum().item() for p in params.values()), 0)


if __name__ == "__main__":
    if "--require-model" in sys.argv:
        sys.argv.remove("--require-model")
        if not (BASE / "model.safetensors").is_file():
            sys.exit("Missing read-only IndicF5 model mount")
    unittest.main()
