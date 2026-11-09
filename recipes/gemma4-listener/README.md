# Gemma 4 native audio listener

**Inactive in the two-mode service:** retained recipe and weights for history, in no active mode and not
callable through core. Dedicated legacy modes are retired. Measurements and descriptions below are
historical; restoring this recipe needs a separate routing/memory review. See [registry](../../docs/registry.md).

Status: planned for Telugu narration edit-proposal benchmark; not a validated editor.

Weights: google/gemma-4-12B-it @ 43c9d014b231474fa7212dbb48a762566c2b255d
in ~/models/audio/gemma-4-12b-it. License: Apache-2.0 per upstream model card.
Recipe gemma4-listener:listener, public model gemma4-12b-listener, port 10050,
40 GiB budget, image karspark/audio-listener:1.0.0-r2.

Dedicated listening mode. General writing remains with the external driver.
Uses the existing chat proxy to carry native input_audio parts; no core API change.
Startup, inference memory, timings, and Telugu quality must be recorded after the first run.
