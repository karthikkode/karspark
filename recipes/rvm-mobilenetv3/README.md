# Studio video with Robust Video Matting

The `studio_video` job places a recorded person over a still background. The MobileNetV3 model
estimates a soft foreground matte with temporal memory. The compositor applies that matte to the
camera footage and carries the microphone audio into the finished MP4. The background supplies
the visual ambience. For a fixed camera, choose a plate with a similar camera height, perspective
and light direction. Inspect fine hair, moving fingers and objects held in the hand on a short take.

Upload both inputs to core. The defaults select `rvm-mobilenetv3`, automatic foreground lighting and colour matching, and a neutral final grade.

```json
{"type":"studio_video","video":"file_camera","background":"file_plate","lighting_match":"auto","background_scale":1.15}
```

Use MCP `compose_studio_video` or SDK `studio_video` to submit the same job. A successful job
publishes `studio.mp4`.

| Option | Default | Effect |
|---|---|---|
| `lighting_match` | `"auto"` | Adjusts the exposure and colour of the recorded person using the visible studio background. Set `"off"` to skip this adjustment. |
| `background_scale` | `1.0` | Zooms the background around its centre after fitting it to the frame. Values from 1 to 2 are accepted. At `1.15`, furniture appears 15% larger while the person keeps the same size. |
| `grade` | `"neutral"` | Applies a final `neutral`, `warm` or `cool` grade to the entire composite. |

For a chest-up shot, compare the height of a chair back or lamp with the presenter. If furniture
looks too small, raise `background_scale` slightly and check which objects the centre crop removes.
If furniture already looks too large at 1, use a wider background. A zoom changes apparent object size.
Camera height, vanishing points and foreground shadows depend on the recorded viewpoint and lighting.

## Camera and output

The renderer uses the displayed camera orientation and individual frame timestamps, including variable
frame rate. Use square-pixel video with even dimensions, up to 4096 × 2160 in either orientation.
It accepts ordinary SDR and tone-maps tagged PQ or HLG to SDR. Use Rec.709 for wide-gamut SDR
exports. The plate is cropped to fill the displayed frame and slightly softened. Match its aspect
ratio to the camera when framing matters. A fixed plate suits a stationary camera.

The worker reduces colour spill at partially transparent edges and uses camera pixels for opaque
skin. Automatic matching compares the first camera frame with the left and right sides of the
fitted background. It holds those measurements throughout the shot and applies bounded exposure
and colour adjustments to the foreground before compositing. Facial detail, expression and
motion come from the recording. Strong cast shadows and reflections in glasses can still reveal
the original lighting. Output is an H.264 MP4 in 8-bit Rec.709. The first audio track is copied for
AAC and encoded to AAC for other supported codecs. A silent recording yields a silent output.

Uploads use the calling key's existing file size limit. Rendering streams frames and saves the
encoded picture and recurrent state at intervals and on pause. Resume decodes up to the checkpoint,
then continues inference using the same first-frame light reference. Jobs paused on r25 finish
with their original look. Core publishes the finished file after audio muxing.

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

## Automatic matching on phone footage

The December 10 release uses core r46, ComfyUI r27 and Fish r21. Core adopted Fish during
the idle-window deployment. An independent download continued. All 135 core tests, 48 graph
and sampler checks, and 13 in-image studio tests passed.

| Live job | Input and background | Running time |
|---|---|---|
| `job_60556818ecaa46e2` and `job_1ebe7963ca5a4e2c` | Same 42 camera frames in warm and cool light | 4.31 s each |
| `job_9fde640f32dd4396` and `job_dc6fe86642f74cc9` | Same 304-frame 720p cut on two furnished sets | 16.05 s and 16.04 s |
| `job_45025c35b4254466` | Untrimmed 18.22 s HEVC phone video with a 90° display rotation | 26.10 s |

All jobs used the default lighting match. Decoded outputs retained the displayed 1280 × 720
dimensions, individual source video presentation times to the output's 90 kHz precision, and
the audio timestamps and compressed AAC packet payloads. In the untrimmed take this covered
544 video frames and 851 audio packets. Some fingers in the near-lens opening gesture had
partial coverage. Cool daylight preserved the recorded warm skin and burgundy fabric in the
test cut. The mean red-minus-blue value in the sampled skin areas was +39.9 in the source,
+63.5 on the warm plate and +32.6 on the cool plate on an 8-bit RGB scale.

The highest observed host memory use was 58.95 GiB with Fish and a downloader resident
(41 snapshots). Both content engines were ready after the final job. The measurements cover
these 720p studio jobs. The wider co-resident content validation remains pending.
