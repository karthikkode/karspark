# Native audio listener

Image: karspark/audio-listener:1.0.0-r2. Inherits the existing ComfyUI r15 ARM64
torch 2.13.0+cu130 / transformers 5.20.2 environment; record the built image digest in the registry.
No Docker socket, no host installs, no runtime model downloads.

r2 adds explicitly pinned audio I/O, librosa, accelerate, FastAPI and uvicorn.
r1 build inspection found those were absent from the parent; no r1 inference was run.

This engine listens to source audio and returns text edit proposals. It does not synthesize audio.
Reach it only through core's OpenAI-compatible API with a project key and the explicit
gemma4-12b-listener model. It rejects text-only requests and inputs over 29.5 seconds.
Longer recordings are split by the caller with exact source offsets and overlapping context.

Deterministic greedy decoding, BF16, SDPA, maximum 6000 generated tokens. Coarse model
timestamps are not safe cut boundaries without acoustic validation and review.
The intended first benchmark is real Telugu narration; accuracy is unverified until measured.
