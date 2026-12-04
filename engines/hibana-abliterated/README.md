# Hibana NVFP4 with Flash-Next residual vectors

`scripts/build-images.sh --hibana-nvfp4-abliterated spark` builds
`karspark/hibana-nvfp4-abliterated:1.4.0-r1` offline from the locally installed
`karspark/hibana-nvfp4:1.4.0-r2` image. The recipe uses the existing weights and draft.
The shared pinned loader validates the residual-vector file and metadata before moving the
43 FP32 directions to the engine device.

The target projects the mean residual along the pinned direction after layers 4 through 46.
Each layer keeps the four streams and subtracts the same FP32 correction from each. The Triton
kernel rounds once to the residual dtype. Prefill, decode, and target verification use the same
forward path. The next layer normalizes the projected streams, and native MTP reads the
projected target activations. The distilled draft weights and existing launcher settings stay in use.
