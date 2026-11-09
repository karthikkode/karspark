import json
from pathlib import Path
import platform

import torch
import triton
from fish_speech.models.text2semantic.fish_omni.fp8_moe import (
    FP8_DTYPE,
    fp8_gemm_supported,
    fp8_moe_forward,
)

checkpoint = Path("/model")
index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
assert len(shards) == 15 and all((checkpoint / name).is_file() for name in shards)
assert (checkpoint / "codec.pth").is_file()
assert platform.machine() == "aarch64"
device = "cuda:0"
assert fp8_gemm_supported([device])
x = torch.full((1, 128), 1 / 128, device=device, dtype=torch.bfloat16)
expert = torch.zeros((1, 1), device=device, dtype=torch.int32)
weights = torch.ones((1, 1), device=device)
gate = torch.ones((1, 256, 128), device=device).to(FP8_DTYPE)
down = torch.ones((1, 128, 128), device=device).to(FP8_DTYPE)
gate_scale = torch.ones((1, 2, 1), device=device)
down_scale = torch.ones((1, 1, 1), device=device)
result = fp8_moe_forward(x, expert, weights, gate, gate_scale, down, down_scale)
expected = 128 * torch.nn.functional.silu(torch.tensor(1.0))
torch.testing.assert_close(result.float().cpu(), torch.full((1, 128), expected), rtol=0.1, atol=0)
print(f"Passed Fish FP8 expert kernel check on {torch.cuda.get_device_name(0)}. PyTorch {torch.__version__}, Triton {triton.__version__}. All 15 model shards and codec visible.")
