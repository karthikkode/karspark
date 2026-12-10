# Studio video with Robust Video Matting

The `studio_video` job places a recorded person over a still background. The MobileNetV3 model
estimates a soft foreground matte with temporal memory. The compositor applies that matte to the
camera footage and carries the microphone audio into the finished MP4. The background supplies
the visual ambience. For a fixed camera, choose a plate with a similar camera height, perspective
and light direction. Inspect fine hair, moving fingers and objects held in the hand on a short take.

Upload both inputs to core. The defaults select `rvm-mobilenetv3` and a neutral grade.

```json
{"type":"studio_video","video":"file_camera","background":"file_plate","grade":"warm"}
```

Use MCP `compose_studio_video` or SDK `studio_video` to submit the same job. A successful job
publishes `studio.mp4`. Use `neutral`, `warm` or `cool` for the grade.

## Camera and output

The renderer uses the displayed camera orientation and individual frame timestamps, including variable
frame rate. Use square-pixel video with even dimensions, up to 4096 × 2160 in either orientation.
It accepts ordinary SDR and tone-maps tagged PQ or HLG to SDR. Use Rec.709 for wide-gamut SDR
exports. The plate is cropped to fill the displayed frame and slightly softened. Match its aspect
ratio to the camera when framing matters. A fixed plate suits a stationary camera.

The worker corrects old-background colour at partially transparent edges, applies a small amount of
background colour there, and uses the original camera RGB for opaque skin. The optional grade affects
the finished composite. Output is an H.264 MP4 in 8-bit Rec.709. The first audio track is copied for
AAC and encoded to AAC for other supported codecs. A silent recording yields a silent output.

Uploads use the calling key's existing file size limit. Rendering streams frames and saves the
encoded picture and recurrent state at intervals and on pause. Resume decodes up to the checkpoint,
then continues inference. Core publishes the finished file after audio muxing.

## Worker and weights

The existing `comfyui:comfy` recipe in content mode runs one worker for each job within its 50 GiB
container. The worker reads local safetensors. Its image contains the
[pinned RVM model implementation and GPL-3.0 license](https://github.com/PeterL1n/RobustVideoMatting/tree/53d74c6826735f01f4406b5ca9075eee27bec094).
The model input is the RGB camera frame. The worker uses the estimated alpha to retain the subject’s
recorded face and expression.

The [checkpoint mirror](https://huggingface.co/SJTU-TES/RobustVideoMatting/tree/3c88b194e7e4efe55e6fe0f81088419df264e8b4)
stores the 15,217,721-byte MobileNetV3 checkpoint. Its SHA-256 is
`3c7c1d92033f7c38d6577c481d13a195d7d80a159b960f4f3119ac7b534cf4f8`.
Fetch this file, wait for `FETCH-OK` in the fetch log, verify the checksum, and convert the tensor
state dictionary for offline loading.

```bash
scripts/fetch-model.sh SJTU-TES/RobustVideoMatting 3c88b194e7e4efe55e6fe0f81088419df264e8b4 vision/rvm-mobilenetv3 rvm_mobilenetv3.pth
ssh spark 'cd ~/models/vision/rvm-mobilenetv3 && echo "3c7c1d92033f7c38d6577c481d13a195d7d80a159b960f4f3119ac7b534cf4f8  rvm_mobilenetv3.pth" | sha256sum -c -'
scripts/convert-weights.sh vision/rvm-mobilenetv3/rvm_mobilenetv3.pth rvm_mobilenetv3.safetensors tensors
```

## Staging verification

Core r45 and ComfyUI r25 were built on the Spark from the core r44 and ComfyUI r24 release.
The core test suite passed 134 tests. The CPU graph and sampler check passed 48 checks. Four CPU
renderer tests ran inside the built image with FFmpeg 7.1.5 and PyAV 19.0.2. They covered the
colour at opaque and translucent pixels, portrait display rotation, variable presentation times,
AAC timestamps and payload, PQ decoding, checkpoint recovery and failure on a truncated stream.
Run `scripts/validate-studio-video.sh spark` to repeat the renderer tests.

The converted safetensors on the Spark has 380 tensors and is 15,134,844 bytes
(SHA-256 `cecc6dc63b2e0b962a9b089add98177f581d388aca858c368683a5c25cb67fb4`).
An isolated two-CPU run with those weights rendered a two-second 512 × 512 pan across
[a public-domain NASA portrait](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).
All 48 video presentation times and durations matched the source. The AAC packet payloads and
timestamps also matched. Saving and restoring the model’s recurrent state produced identical
foreground and alpha on the next test frame. The face remained recognizable and the test plate
replaced the room. The model also removed much of the astronaut's helmet and left a soft artifact
at its lower edge. Check props and hair on the actual take before approving an edit.
The [sample comparison](../../docs/validation/2026-12-10-studio-video-cpu.jpg) shows the source on
the left and the composite on the right. Phone footage still needs visual review for hair, hand motion and props.

## Live GPU check

On December 10 the idle-window deployment moved core from r44 to r45 and ComfyUI from r24 to r25.
Core adopted the running Fish r21 container. A model download continued during the restart.
The validation used the owner key to upload the same camera sample and plate through the core API.
Job `job_e77fb14c659645a5` succeeded in 3.50 s of reported running time and produced a 229,602-byte
H.264 MP4. All 48 video frame times and durations, all 95 AAC packet times and durations, and the
complete AAC payload matched the source. Across the clip the largest per-frame mean absolute RGB
error in the face patch was 2.36/255 against the source. The background patch was within 0.67/255
of the plate by the same measure. Four host samples reached 56.35 GiB used and 64.7 °C. Both content
engines were ready after the job and the studio worker had exited. This measurement covers a
two-second 512 × 512 sample.
