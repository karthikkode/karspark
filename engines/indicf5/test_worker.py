"""CPU-only contract, deterministic interrupted training, and paired output checks."""
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

import worker


class Toy:
    device = torch.device("cpu")
    pause = None

    def __init__(self):
        self.p = torch.nn.Parameter(torch.zeros(4))
        self.enabled = True

    def adapters(self):
        return {"test": self.p}

    def set_enabled(self, value):
        self.enabled = value

    def check_text(self, text):
        if not text:
            raise ValueError("empty text")

    def synthesize(self, pcm, ref, text, seed):
        return pcm + (self.p.detach().mean() if self.enabled else 0.)

    def mel(self, pcm):
        return torch.ones(len(pcm) // 256 + 1, 100)

    def loss(self, mels, texts):
        if Toy.pause:
            Toy.pause.touch()
            Toy.pause = None
        return (self.p - torch.rand(4) - random.random()).square().mean()


class WorkerTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        tmp = Path(root.name)
        for where in ("JOBS", "STORE"):
            patcher = patch.object(worker, where, tmp / where)
            patcher.start()
            self.addCleanup(patcher.stop)
            getattr(worker, where).mkdir()
        self.probe = dict(id="probe", text="కొత్త మాట")

    def job(self, n, prior=None):
        job = worker.JOBS / f"job_{n:016x}"
        inputs = job / "in"
        inputs.mkdir(parents=True)
        (job / "out").mkdir()
        wav = inputs / "clips_0.wav"
        worker.wav(wav, torch.full((24000,), 0.1))
        row = dict(id="clip", frames=24000, text="తెలుగు", sha256=worker.sha(wav.read_bytes()))
        manifest = inputs / "manifest.json"
        plan = dict(reference=0, clips=[row])
        if prior is not None:
            plan.update(action="audition", targets=[self.probe], epoch=5, adapter_job=prior)
        else:
            plan.update(action="train", probes=[self.probe])
        worker.save_json(manifest, plan)
        return job, dict(model=worker.MODEL, seed=9, job_dir=str(job), clips=[str(wav)], manifest=str(manifest))

    def test_pause_resume(self):
        first, original = self.job(1)
        self.assertEqual(worker.run(original, Toy)["state"], "succeeded")
        new, spec = self.job(2)
        Toy.pause = new / "PAUSE"
        with self.assertRaises(worker.Paused):
            worker.run(spec, Toy)
        self.assertFalse((worker.STORE / new.name / "complete.json").exists())
        (new / "PAUSE").unlink()
        self.assertEqual(worker.run(spec, Toy)["state"], "succeeded")
        for epoch in range(1, 11):
            name = f"e{epoch:02d}.safetensors"
            a, b = [load_file(str(worker.STORE / job.name / name))["test"] for job in (first, new)]
            self.assertTrue(torch.equal(a, b))
        result = json.loads((new / "out/report.json").read_text())
        self.assertEqual((result["steps"], len(result["outputs"])), (10, 5))
        trial, request = self.job(3, new.name)
        outputs = worker.run(request, Toy)["outputs"]
        self.assertEqual(len(outputs), 3)
        for name in ("base-probe.wav", "e05-probe.wav"):
            self.assertEqual((trial / "out" / name).read_bytes(), (new / "out" / name).read_bytes())
        request["seed"] += 1
        with self.assertRaisesRegex(ValueError, "Training job mismatch"):
            worker.run(request, Toy)

    def test_invalid_inputs(self):
        job, spec = self.job(4)
        manifest = Path(spec["manifest"])
        plan = json.loads(manifest.read_text())
        plan["probes"][0]["id"] = "../escape"
        worker.save_json(manifest, plan)
        with self.assertRaisesRegex(ValueError, "repeated id"):
            worker.run(spec, Toy)
        plan["probes"][0]["id"] = "probe"
        worker.save_json(manifest, plan)
        Path(spec["clips"][0]).write_bytes(b"wrong clip")
        with self.assertRaisesRegex(ValueError, "WAV hash"):
            worker.run(spec, Toy)
        self.assertFalse((worker.STORE / job.name).exists())

    def test_schedule(self):
        rows = [dict(frames=24000)] * 25 + [dict(frames=360000)] * 7
        groups = list(worker.batches(rows))
        self.assertEqual([len(g) for g in groups], [24, 6, 2])
        self.assertEqual([i for group in groups for i in group], list(range(len(rows))))
        self.assertEqual(worker.learning_rate(166, 1660), .0001)
        self.assertLess(worker.learning_rate(1660, 1660), 1e-6)
