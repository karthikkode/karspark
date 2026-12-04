# Hibana NVFP4 with Flash-Next residual vectors

`scripts/build-images.sh --hibana-nvfp4-abliterated spark` builds
`karspark/hibana-nvfp4-abliterated:1.4.0-r4` from the locally installed
`karspark/hibana-nvfp4:1.4.0-r2` image. The script stages the pinned CUDA source and its Apache license
on the workstation. Docker compiles the extension for SM121 with networking disabled. The recipe
uses the existing weights and draft.
The shared pinned loader validates the residual-vector file and metadata before moving the
43 FP32 directions to the engine device.

The target projects the mean residual along the pinned direction after layers 4 through 46.
Each layer keeps the four streams and subtracts the same FP32 correction from each. The Triton
kernel rounds once to the residual dtype. Prefill, decode, and target verification use the same
forward path. The next layer normalizes the projected streams, and native MTP reads the
projected target activations. The distilled draft weights and existing launcher settings stay in use.

`KARSPARK_NVFP4_EXPERT_OVERLAP=1` schedules the shared expert on a side CUDA stream for up to 16
decode or verify rows. `KARSPARK_NVFP4_SMALL_MOE=1` selects the shape-specialized NVFP4 kernel on
SM121 for one through nine rows of Flash-Next's 2,560 by 640 expert shape. The kernel consumes the
same packed checkpoint and activation scales and skips the out-of-range expert IDs for empty slots.
Prefill and larger decode or verify batches use the existing CUTLASS path. The small kernel can
round differently from CUTLASS.
[Pinned CUDA source](https://github.com/SSHdotCodes/qwen-3.8-flash-next-pro6000/blob/8e5be4440eeea37d31994b0845d1344201de7741/serve/qwenfast/qf_moe.cu)
