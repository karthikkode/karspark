"""Verify the projection with synthetic inputs and a CUDA graph when CUDA is available."""

from __future__ import annotations

import unittest

import torch

from hibana.model.flashnext.pinned_residual_vectors import ResidualVectors as Reference
from hibana.model.flashnext.residual_vectors import ResidualVectors


WIDTH = 2560
FIRST_LAYER = 4


def random_rows(rows: int, dtype: torch.dtype, device: str, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, 4 * WIDTH + 16, generator=generator).to(device=device, dtype=dtype)[:, :4 * WIDTH]


def random_directions(device: str) -> torch.Tensor:
    generator = torch.Generator().manual_seed(2)
    samples = torch.randn(43, WIDTH, generator=generator)
    return torch.nn.functional.normalize(samples, dim=-1).to(device)


class ProjectionTest(unittest.TestCase):
    def test_cpu_preserves_stream_differences_and_removes_the_mean_component(self) -> None:
        directions = torch.zeros(43, WIDTH, dtype=torch.float32)
        directions[:, 10] = 1
        source = torch.zeros(3, 4, WIDTH, dtype=torch.bfloat16)
        source[..., 10] = torch.tensor([2, 4, 8, -6])
        source[..., 20] = 3
        expected = source.clone()
        expected[..., 10] -= 2
        got = ResidualVectors(directions, 1.0).apply(FIRST_LAYER, source.flatten(1))
        torch.testing.assert_close(got, expected.flatten(1), rtol=0, atol=0)
        self.assertEqual(source[0, :, 10].tolist(), [2, 4, 8, -6])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_gpu_matches_torch_in_decode_verify_and_prefill(self) -> None:
        directions = random_directions("cuda")
        for rows in (1, 4, 8, 32, 512):
            for scale in (1.0, 0.5, -0.5):
                with self.subTest(rows=rows, scale=scale):
                    source = random_rows(rows, torch.bfloat16, "cuda")
                    reference = Reference(directions, scale).apply(23, source)
                    output = ResidualVectors(directions, scale).apply(23, source)
                    self.assertEqual(output.dtype, source.dtype)
                    self.assertTrue(torch.isfinite(output).all().item())
                    # FP32 reduction order may move a result across a BF16 rounding boundary.
                    torch.testing.assert_close(output.float(), reference.float(), rtol=0.008, atol=3e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_graph_replay_reads_current_rows(self) -> None:
        directions = random_directions("cuda")
        vectors = ResidualVectors(directions, 1.0)
        source = random_rows(8, torch.bfloat16, "cuda")
        setup_stream = torch.cuda.Stream()
        setup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(setup_stream):
            for _ in range(2):
                vectors.apply(FIRST_LAYER, source)
        torch.cuda.current_stream().wait_stream(setup_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = vectors.apply(FIRST_LAYER, source)
        source.copy_(random_rows(8, torch.bfloat16, "cuda", seed=3))
        graph.replay()
        torch.testing.assert_close(output, vectors.apply(FIRST_LAYER, source), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
