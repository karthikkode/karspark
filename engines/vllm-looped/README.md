# Looped Flash-Next on vLLM

This engine documents the retired vLLM loop trials. Their recipe files are available in git
history, and the vector loader is shared with the native Hibana abliteration build.

`karspark/vllm-looped:0.34.0-r1` uses the official Linux ARM64 vLLM 0.34.0 image at
`sha256:e40eb98263fa13418dda684147d73e8ec4a2b0e056a37e955dc189cd1b11dd16` and the
[Looped Qwen4Exp plugin](https://github.com/jasontitus/loopedqwen-next/tree/f5a65e6eec17505dc26b862bc91209a13ab86bf5).
The build helper checks the upstream archive SHA-256, applies the local patches and builds a
pure-Python wheel on the workstation. The image installs that wheel offline, validates its plugin
registration metadata and exercises the vector implementation with synthetic CPU tensors.

`scripts/build-images.sh --vllm-looped spark` builds the opt-in `0.34.0-r2` image. The eager and
graph-only benchmark recipes use the r1 image from commit `5759700`. Core starts the images as
normal Flash-Next recipes. The installed model, learned loop adapter and vectors mount read-only, and
vLLM serves local files with Hugging Face in offline mode. Native
[disk PLE offload](https://docs.vllm.ai/en/v0.34.0/features/engram/#disk-offload-qwen4exp) reads the
n-gram rows from NVMe, leaving unified memory for the model and cache. The extra recurrent pass
adds attention cache and Gated DeltaNet state for the repeated layers. Context capacity and latency
are measured separately from the engine build and the existing Hibana results.

The r2 image lets the native MTP proposer draft against the combined loop and vectors. The loop
forward writes the combined four-stream activation to the same buffer stock vLLM uses for MTP.
The recipe uses standard rejection sampling against the looped target.
