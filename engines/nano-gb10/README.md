# Alzeo Nano GB10

The Dockerfile comes from Alzeo v1.70.0 at commit `e34f9313098351ba5cc3b31f8120596049e77268`. It pins the GB10 engine package by digest and verifies the vendor runtime files against Alzeo's manifest during the build. The upstream MIT license is included here.

Core starts the resulting `karspark/nano-gb10:1.70.0-r1` image. The [recipe](../../recipes/mistral-5-nano/README.md) mounts the pinned checkpoint read-only and stores kernel caches under `~/engines/nano-gb10/cache`.
