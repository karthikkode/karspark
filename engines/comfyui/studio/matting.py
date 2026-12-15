"""Stateful RVM person alpha, one instance per source shot."""
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rvm.model import MattingNetwork


WEIGHTS = Path("/models/vision/rvm-mobilenetv3/rvm_mobilenetv3.safetensors")
STATE_KEYS = ("r1", "r2", "r3", "r4")


class TemporalMatte:
    def __init__(self, weights=WEIGHTS, device="cuda"):
        self.device = torch.device(device)
        self.network = MattingNetwork("mobilenetv3", pretrained_backbone=False).eval()
        self.network.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
        self.network.to(self.device)
        self.recurrent = [None] * 4
        self.frame_shape = None

    @torch.inference_mode()
    def predict_foreground(self, frame_rgb):
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.dtype != np.uint8:
            raise ValueError("RVM requires RGB uint8 frames")
        shape = frame_rgb.shape[:2]
        if self.frame_shape is not None and shape != self.frame_shape:
            raise ValueError("Frame size changed during temporal video matting")
        source = torch.from_numpy(np.ascontiguousarray(frame_rgb)).permute(2, 0, 1).unsqueeze(0)
        source = source.to(self.device, dtype=torch.float32).div_(255)
        # The author's portrait presets use a ~480-pixel long edge for the
        # recurrent pass. Its guided filter refines the alpha at source size.
        ratio = min(1.0, 480 / max(shape))
        foreground, alpha, *self.recurrent = self.network(source, *self.recurrent, downsample_ratio=ratio)
        self.frame_shape = shape
        foreground = foreground[0].permute(1, 2, 0).mul(255).round().to(torch.uint8)
        return foreground.cpu().numpy(), alpha[0, 0].cpu().numpy()

    def save(self, path):
        """Caller publishes this file with the corresponding encoded segment."""
        if self.frame_shape is None:
            raise ValueError("Cannot save RVM state before the first frame")
        height, width = self.frame_shape
        metadata = {"version": "rvm-mobilenetv3-1", "height": str(height), "width": str(width)}
        states = {key: tensor.cpu().contiguous() for key, tensor in zip(STATE_KEYS, self.recurrent)}
        save_file(states, str(path), metadata=metadata)

    def restore(self, path):
        with safe_open(str(path), framework="pt", device="cpu") as saved:
            metadata = saved.metadata() or {}
            if metadata.get("version") != "rvm-mobilenetv3-1" or set(saved.keys()) != set(STATE_KEYS):
                raise ValueError("Incompatible RVM checkpoint")
            shape = (int(metadata["height"]), int(metadata["width"]))
            if min(shape) <= 0:
                raise ValueError("Invalid RVM checkpoint frame size")
            ratio = min(1.0, 480 / max(shape))
            height, width = (int(d * ratio) for d in shape)
            states = []
            for key, channels in zip(STATE_KEYS, (16, 20, 40, 64)):
                height, width = (height + 1) // 2, (width + 1) // 2
                state = saved.get_tensor(key)
                if state.shape != (1, channels, height, width) or state.dtype != torch.float32:
                    raise ValueError(f"Invalid RVM checkpoint tensor {key}")
                states.append(state.to(self.device))
            self.recurrent = states
            self.frame_shape = shape
