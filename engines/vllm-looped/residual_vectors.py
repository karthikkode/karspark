"""Optional Flash-Next residual projection for a single model worker."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import logging
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

_DIRECTIONS_SHA256 = "bb311e37712e359e53f47da4fa8eda053a9d0d4b878ac172cd34287162bb15ec"
_METADATA_SHA256 = "0ce59731c3d44ff3bdc9cb5c33089a42148d35447afaee6ffd134cd75df9f9cb"
_LAYER_IDS = tuple(range(4, 47))
_HIDDEN_SIZE = 2560
_STREAMS = 4

logger = logging.getLogger("vllm.karspark.residual_vectors")


def load_pinned_directions(path: Path) -> np.ndarray:
    """Read the pinned Mambavtt vector pack and its metadata without pickle."""
    if path.suffix != ".npz":
        raise ValueError("KARSPARK_RESIDUAL_VECTOR_FILE must name a local .npz file")
    data, metadata = path.read_bytes(), path.with_suffix(".json").read_bytes()
    if sha256(data).hexdigest() != _DIRECTIONS_SHA256 or sha256(metadata).hexdigest() != _METADATA_SHA256:
        raise ValueError("Flash-Next vector pack or metadata does not match the pinned release")
    description = json.loads(metadata)
    if (description["direction_sha256"] != _DIRECTIONS_SHA256 or description["layers"] != list(_LAYER_IDS)
            or description["hidden_size"] != _HIDDEN_SIZE):
        raise ValueError("Flash-Next vector metadata disagrees with its expected layer geometry")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        layers = archive["layers"]
        directions = archive["directions"]
    if not np.array_equal(layers, _LAYER_IDS) or directions.shape != (len(_LAYER_IDS), _HIDDEN_SIZE):
        raise ValueError("Unexpected Flash-Next vector layers or shape")
    if (directions.dtype != np.float32 or not np.all(np.isfinite(directions))
            or not np.allclose(np.linalg.norm(directions, axis=1), 1.0, rtol=0.0, atol=1e-5)):
        raise ValueError("Flash-Next directions must be finite, unit-length float32 vectors")
    return directions


class ResidualVectors:
    def __init__(self, directions: torch.Tensor, scale: float) -> None:
        # Keep one fixed device tensor per layer. Forward never reads the
        # file, makes a host transfer, or branches on tensor values.
        self.directions = dict(zip(_LAYER_IDS, directions.unbind(0), strict=True))
        self.scale = scale

    @classmethod
    def from_environment(cls, *, num_layers: int, hidden_size: int, streams: int,
                         device: torch.device) -> ResidualVectors | None:
        scale = float(os.environ.get("KARSPARK_RESIDUAL_VECTOR_SCALE", "0"))
        if not math.isfinite(scale):
            raise ValueError("KARSPARK_RESIDUAL_VECTOR_SCALE must be finite")
        if scale == 0:
            return None
        if (num_layers, hidden_size, streams) != (48, _HIDDEN_SIZE, _STREAMS):
            raise ValueError("The pinned residual vectors require 48 Flash-Next layers with four 2560-wide streams")
        file_name = os.environ.get("KARSPARK_RESIDUAL_VECTOR_FILE")
        if not file_name:
            raise ValueError("KARSPARK_RESIDUAL_VECTOR_FILE is required for a nonzero vector scale")
        import torch

        directions = torch.from_numpy(load_pinned_directions(Path(file_name))).to(device=device)
        logger.info("Loaded %d pinned Flash-Next residual vectors at scale %g", len(_LAYER_IDS), scale)
        return cls(directions, scale)

    def has_layer(self, layer: int) -> bool:
        return layer in self.directions

    def apply(self, layer: int, hidden: torch.Tensor) -> torch.Tensor:
        """Project the mean of the four streams, preserving their differences."""
        streams = hidden.unflatten(-1, (_STREAMS, _HIDDEN_SIZE))
        direction = self.directions[layer]
        pooled = streams.mean(dim=-2, dtype=direction.dtype)
        component = (pooled * direction).sum(dim=-1, keepdim=True)
        update = component * direction
        if self.scale != 1.0:
            update = update * self.scale
        return (streams - update.unsqueeze(-2)).to(dtype=hidden.dtype).flatten(-2)
