# ACE Music v1 Flash

Use `model="ace-music-v1-flash"` with the existing `music` job in content mode. The implementation
was first deployed on core r50 and ComfyUI r31. Check `GET /v1/models` for the model name on the running system.
The [ComfyUI recipe](../comfyui/README.md) runs one offline worker per job in its shared 50 GiB
media budget. The default music model remains [ACE-Step XL Base](../acestep-v15-xl-base/README.md).

## Request an instrumental

Send this body to `POST /v1/jobs`. The [MCP tool](../../docs/mcp.md) is `generate_music`. In the
[Python SDK](../../clients/python/README.md), use `ks.music(prompt, model="ace-music-v1-flash", ...)`.
All three accept the same musical controls.

```json
{
  "type": "music",
  "model": "ace-music-v1-flash",
  "prompt": "Instrumental documentary theme. Muted piano, a low cello pulse and restrained drums. Leave room for speech in the first half, then let the strings rise.",
  "duration": 35,
  "bpm": 100,
  "keyscale": "D minor",
  "seed": 24
}
```

| Field | Meaning |
| --- | --- |
| `prompt` | Required musical description, 1–1,500 characters with some non-whitespace text. |
| `duration` | Target length in seconds, 10–60. Defaults to 25. |
| `bpm` | Optional integer tempo from 30 to 300. |
| `keyscale` | Optional note A–G, an optional sharp or flat and either `major` or `minor`. Examples include `F# major` and `Bb minor`. |
| `seed` | Integer from 0 to 4,294,967,295. Defaults to 0. |
| `abc_score` | Optional inline ABC notation string, 1–8,000 characters. Include a `K:` key header and a complete bar ending in a barline. Only Flash accepts a score. The prompt is still required. |

For a written motif, include the ABC text directly in the request. A compact example in D minor follows.

```json
{"type":"music","model":"ace-music-v1-flash","prompt":"Instrumental piano and soft bowed strings. Repeat the four-bar motif quietly.","abc_score":"X:1\nT:Dawn\nM:4/4\nL:1/4\nQ:1/4=100\nK:Dm\nD F A2 | G F E2 | D E F A | G E D2 |]","seed":24}
```

Download `music.wav` and `receipt.json` from the completed job. Flash writes 24-bit PCM stereo at
48 kHz. The receipt distinguishes `requested_duration` from the rendered `duration` in seconds.
The latter equals `samples` per channel divided by `sample_rate`. Place precise accents in the editor and trim the
cue against the picture. Keep the receipt with the WAV.

A pause stops the Flash worker. Resume restarts composition from the same seed. A long job can
therefore repeat work after preemption. See [scheduling](../../docs/scheduler.md).

## Runtime and validation

The worker uses the stock Transformers BF16 language model with two loop visits, the diffusion
transformer and the audio decoder from [the pinned code release](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/73ec27d10620fcfb670c9ff6bc588b6a22bfd76e).
The optional DSpark drafter is staged and remains unused. The [image build](../../engines/ace-music-v1-flash/Dockerfile)
isolates the Flash dependencies inside the existing ComfyUI image.

On 2026-12-12 all 22 model files on the Spark matched the pinned upstream sizes and hashes.
Four instrumental renders on the GB10 with Fish r21 resident each produced 38.4 seconds
of stereo PCM24. Two used an ABC score. The worker took 87.44–96.34 seconds per render and
reported up to 4.75 GiB of PyTorch CUDA allocations. Core waits for at least 30 GiB available
after eviction. Whole-host peak and live pause behaviour remain unmeasured.
The portable backend uses a build-time cache argument fix for Transformers 5.20.2.
Listen in mono before finishing a mix. One of the four renders had opposing left and right
upper frequencies. See the
[registry](../../docs/registry.md) and [content validation notes](../../docs/content-validation.md).

## Weights

The [pinned release](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/24af681c6be59f85cca8213a898de2e0b854ea04)
includes the BF16 language model with loop weights and tokenizer, the optional
DSpark drafter, the DiT and its tokenizer, and the audio decoder. This selection
also retains both upstream license files. The 22 files total 13,667,266,336 bytes.

Run the repository fetcher from the project root to reproduce the selection.

```bash
scripts/fetch-model.sh ACE-Music/ACE-Music-V1-Flash 24af681c6be59f85cca8213a898de2e0b854ea04 audio/ace-music-v1-flash config.json 'lm/*' 'drafter/*' 'dit/*' 'decoder/*' LICENSE LICENSE-APACHE-2.0.txt
```

The fetcher records the revision in `~/models/audio/ace-music-v1-flash/HF_REVISION`.
