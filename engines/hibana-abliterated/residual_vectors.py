"""Apply the pinned Flash-Next residual projections in a single GPU launch per layer."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .pinned_residual_vectors import ResidualVectors as PinnedResidualVectors


@triton.jit
def _project_rows(X, Direction, Y, row_stride, HIDDEN: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < HIDDEN
    source = X + row * row_stride + col
    dest = Y + row * (4 * HIDDEN) + col

    stream0 = tl.load(source, mask=valid, other=0.0).to(tl.float32)
    stream1 = tl.load(source + HIDDEN, mask=valid, other=0.0).to(tl.float32)
    stream2 = tl.load(source + 2 * HIDDEN, mask=valid, other=0.0).to(tl.float32)
    stream3 = tl.load(source + 3 * HIDDEN, mask=valid, other=0.0).to(tl.float32)
    direction = tl.load(Direction + col, mask=valid, other=0.0)
    mean = (stream0 + stream1 + stream2 + stream3) * 0.25
    component = tl.sum(mean * direction, axis=0)
    update = (component * direction) * SCALE

    tl.store(dest, stream0 - update, mask=valid)
    tl.store(dest + HIDDEN, stream1 - update, mask=valid)
    tl.store(dest + 2 * HIDDEN, stream2 - update, mask=valid)
    tl.store(dest + 3 * HIDDEN, stream3 - update, mask=valid)


class ResidualVectors(PinnedResidualVectors):
    def apply(self, layer: int, hidden: torch.Tensor) -> torch.Tensor:
        """Compute in FP32 and round the updated streams to the input dtype on store."""
        if hidden.device.type != "cuda":
            return super().apply(layer, hidden)

        direction = self.directions[layer]
        width = direction.numel()
        if hidden.ndim != 2 or hidden.shape[1] != 4 * width or hidden.stride(-1) != 1:
            raise ValueError("Flash-Next residuals must be rows of four contiguous hyper-connection streams")
        if not hidden.shape[0]:
            return hidden

        result = hidden.new_empty(hidden.shape)
        _project_rows[(hidden.shape[0],)](
            hidden, direction, result, hidden.stride(0), width, self.scale,
            triton.next_power_of_2(width), num_warps=8, enable_fp_fusion=False,
        )
        return result
