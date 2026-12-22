# TensorFold for Mia's single-Spark DeepSeek 1214

`karspark/tensorfold-mia:1214-r1` builds through `scripts/build-images.sh --tensorfold-mia`.
The release builder fetches MiaAI-Lab revision `b08c3201e943558f85cfce5b90d933b53051b542`
for its 102 patches and runtime defaults. The Dockerfile adapts Mia's Zig build with
TensorFold `83b5b7f186570f74066f31454b43f499d54a8628` and embeds the pinned reference tools.
Mia's Apache license and notices accompany the modified scripts. Core includes Mia's
io_uring seccomp profile because Docker reads it in the client process.

The core-managed container runs the offline preparation and server in sequence. It never
runs upstream host management, network setup, downloaders or sidecars. Raw weights mount
read-only. Derived weights stay under models/llm. Kernel assets, calibration and session
state persist under engines/tensorfold-mia/r1-dspark with drafts enabled.
The previous r1 cache is retained for the non-draft profile. Bump the image and cache revision when changing
kernel inputs. Check both fetch markers before an approved release. See the
[recipe](../../recipes/deepseek-v4.1-flash/README.md) for the memory constraints.
