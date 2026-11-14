# LTX 2.5 Layout to Render trial

Status: upstream support confirmed. Us & Mischief rendered the local Blender blockout and prepared the 105-frame comparison fixture. KarSpark inference has yet to be tested. On 2026-11-14 Hugging Face returned 403 for the pinned workflow manifest with the Spark downloader credential. Obtain access to the adapter repository before scheduling the weight download or a rollout.

## Why run the trial

The existing LTX 2.5 video job controls the opening and optional closing frame. The talking-video job is driven by an uploaded waveform and works best on single-speaker close-ups. The S24–S25 transition in the pilot also needs stable hand contact, a consistent set, and a repeatable camera move. Test whether a matching 3D guide improves those frames when dialogue and editorial timing are held fixed.

Lightricks’ **Layout to Render** ComfyUI workflow accepts a regular RGB playblast plus a look frame that matches the playblast’s opening composition. It returns silent picture. Use 24 fps, spatial multiples of 64 and `8n+1` frames. Its published setup uses BF16 transformer and text encoder files. KarSpark uses INT8 ConvRot and a checkpointable sampler. Test that combination before exposing a capability. [Layout to Render guide](https://docs.ltx.io/open-source-model/vfx-post-production/layout-to-render) · [workflow compatibility](https://docs.ltx.io/open-source-model/reference/workflow-asset-compatibility/)

| Input | Verified upstream provenance |
| --- | --- |
| Adapter | `Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render` at `bd765d5592f0ae78457162852a353b6a375cb00f`, gated. File `ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors` (1,308,787,439 bytes), SHA-256 `77567d81d71b4df558d622dffc0ec218ba1e22c69b2932f6fa12f34772697eae`. Published strength 1.0. |
| ComfyUI workflow | `LTX-2.5_ICLoRA_Layout_To_Render_Two_Stage_Distilled.json` from the same pinned repository. Inspect the graph before introducing or pinning its nodes in KarSpark. |
| Custom nodes | The vendor workflow uses ComfyUI-LTXVideo. Candidate source checked during research is `ced6bad92b82f90028e1e1fd5a37527302550fc5`. Existing core/ComfyUI images package KarSpark’s own nodes. |

[Pinned adapter files](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render/tree/bd765d5592f0ae78457162852a353b6a375cb00f) · [ComfyUI-LTXVideo source](https://github.com/Lightricks/ComfyUI-LTXVideo/tree/ced6bad92b82f90028e1e1fd5a37527302550fc5)

## Trial sequence

1. Lock the outgoing two-shot pose and the pullback in a Blender playblast. For the first model test, use a 97- or 105-frame excerpt that spans the contact and move at 576×1024, and make a matched Klein look frame from its first frame. Record the guide, look frame, review range, seed and prompt.
2. After download approval, fetch the pinned adapter via `scripts/fetch-model.sh` into `~/models/video/ltx-2.5-layout`, verify the hash, and inspect the pinned workflow. Fit the smallest necessary node set into the existing ComfyUI recipe. Start with the resident INT8 stack, measure actual whole-box memory and thermals, and stop if the model cannot be safely admitted alongside Fish.
3. Adapt control as a named workflow behind karspark-core. Map an uploaded guide and look frame to known nodes and the fixed, versioned adapter. Preserve bound input lengths, mobile orientation, existing video contracts and the media pause/cancel/resume behavior. Verify node types and filenames with the CPU graph check, run the core suite, then deploy only with restart approval. Use one short owner trial to measure load, run time, phase memory and the frame count returned. Update the registry, ComfyUI recipe and caller/API docs together when the trial reaches the recipe.
4. Compare against the existing cut at native speed with the same mix, then step through frames around the handoff. Record camera alignment, character identity and eye direction, hand-to-shoulder contact, small-face stability, prop placement, lighting, and time spent choosing a take. Treat the control as useful if it reliably preserves the camera and contact and needs less continuity repair. If a particular beat still drifts, route that beat to a rigged Blender shot.

LTX 2.5 also has an upstream Union Control workflow that uses the specific LTX 2.3 Union Control IC-LoRA for depth, pose or edges. It is a candidate if RGB Layout to Render fails. Test audio conditioning and any character LoRA individually before trying them in combination with a layout adapter. [LTX Union Control guide](https://docs.ltx.io/open-source-model/feature-guides/structural-control/union-control)
