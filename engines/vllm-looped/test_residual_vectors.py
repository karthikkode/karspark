from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless
from unittest.mock import patch
import json
import os

import numpy as np

import residual_vectors as rv


def fixture_directions() -> np.ndarray:
    directions = np.zeros((43, 2560), dtype=np.float32)
    directions[:, 17] = 1
    return directions


class ResidualVectorsTest(TestCase):
    def test_pinned_file_and_metadata(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.npz"
            directions = fixture_directions()
            np.savez(path, layers=np.arange(4, 47, dtype=np.int32), directions=directions)
            direction_hash = sha256(path.read_bytes()).hexdigest()
            metadata = json.dumps({"direction_sha256": direction_hash, "layers": list(range(4, 47)),
                                   "hidden_size": 2560}).encode()
            path.with_suffix(".json").write_bytes(metadata)
            with patch.multiple(rv, _DIRECTIONS_SHA256=direction_hash, _METADATA_SHA256=sha256(metadata).hexdigest()):
                np.testing.assert_array_equal(rv.load_pinned_directions(path), directions)
                path.write_bytes(path.read_bytes() + b"x")
                with self.assertRaisesRegex(ValueError, "pinned release"):
                    rv.load_pinned_directions(path)

    def test_disabled_uses_no_files_or_tensor_library(self) -> None:
        with patch.dict(os.environ, {"KARSPARK_RESIDUAL_VECTOR_FILE": "/missing.npz"}, clear=True):
            self.assertIsNone(rv.ResidualVectors.from_environment(num_layers=0, hidden_size=0, streams=0, device="cpu"))

    @skipUnless(find_spec("torch"), "Torch is required for tensor projection tests")
    def test_mean_projection_preserves_stream_differences_and_dtype(self) -> None:
        import torch

        vectors = rv.ResidualVectors(torch.from_numpy(fixture_directions()), 1.0)
        self.assertFalse(vectors.has_layer(3))
        self.assertTrue(vectors.has_layer(4))
        hidden = torch.zeros((2, 4, 2560), dtype=torch.bfloat16)
        hidden[..., 17] = torch.tensor([[1, 2, 3, 4], [2, 4, 6, 8]])
        hidden[..., 21] = 7
        projected = vectors.apply(4, hidden.flatten(-2)).unflatten(-1, (4, 2560))
        self.assertEqual(projected.dtype, hidden.dtype)
        torch.testing.assert_close(projected[:, :, 17].mean(dim=-1), torch.zeros(2, dtype=hidden.dtype))
        torch.testing.assert_close(projected[:, 1:, 17] - projected[:, :1, 17], hidden[:, 1:, 17] - hidden[:, :1, 17])
        torch.testing.assert_close(projected[:, :, 21], hidden[:, :, 21])

    @skipUnless(find_spec("torch"), "Torch is required for tensor projection tests")
    def test_projection_keeps_exact_update_for_unit_and_nonunit_scales(self) -> None:
        import torch

        generator = torch.Generator().manual_seed(8)
        direction = torch.nn.functional.normalize(torch.randn((43, 2560), generator=generator), dim=-1)
        for dtype in (torch.bfloat16, torch.float32):
            hidden = torch.randn((4, 4, 2560), generator=generator, dtype=dtype)
            hidden[:, 0] *= 100
            pooled = hidden.mean(dim=-2, dtype=torch.float32)
            component = (pooled * direction[0]).sum(dim=-1, keepdim=True)
            for scale in (1.0, 0.5, -0.5):
                with self.subTest(dtype=dtype, scale=scale):
                    original = (hidden - (component * direction[0] * scale).unsqueeze(-2)).to(dtype).flatten(-2)
                    actual = rv.ResidualVectors(direction, scale).apply(4, hidden.flatten(-2))
                    self.assertTrue(torch.equal(actual.view(torch.uint8), original.view(torch.uint8)))


if __name__ == "__main__":
    main()
