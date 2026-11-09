# Fish Audio Drama 3

| Item | Value |
| --- | --- |
| Checkpoint | [fishaudio/drama-3 at 78e5ab79](https://huggingface.co/fishaudio/drama-3/tree/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216) |
| Full revision | `78e5ab79e49aa9a25abe8799eff2c4d73a1c3216` |
| Weights | `~/models/audio/fish-drama-3` (41,502,571,262 bytes) |
| Runtime | [Native ARM64 Fish Speech image](../../engines/fish-drama-3/README.md) |
| Status | All 25 checkpoint files passed upstream checksum verification. The ARM64 image passed its FP8 kernel smoke test on GB10. Full checkpoint load and a reference-conditioned speech job passed through core r28 with runtime r5. Core r29 accepts reference transcripts up to 4,000 characters. Runtime r10 defaults to temperature 0.7, top-p 1.0, top-k 0 and `epsilon_cutoff` 0.001, and jobs can override them. |

Fish Audio specifies at least 48 GB GPU memory for the official FP8 weights. The pinned checkpoint includes its codec. Review the [license in the pinned checkpoint](https://huggingface.co/fishaudio/drama-3/blob/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216/LICENSE) before production use.

Fetch with `bash scripts/fetch-model.sh fishaudio/drama-3 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216 audio/fish-drama-3`. Check `~/models/audio/fish-drama-3.fetch.log` for `FETCH-OK`.

## Clone comparison

Use the same clean 10–15 second Indian English recording in both models. Save the exact transcript beside it for Fish Speech. Generate the same English narration without performance tags on the first pass. Start with the E-L01 opening, which includes Vajpayee, Pokhran, and Rajasthan. Then use a longer section with questions and pauses. Listen for accent, names, pauses, pitch variation and consistency across paragraphs. Keep the reference and results local to the project.

Fish Speech uses `tools/api_server.py --llama-checkpoint-path /model --device cuda:0` with the model mounted at `/model`. Its client accepts the clip and its exact transcript through `--reference_audio` and `--reference_text`. Use `--reference_speaker 0` and prefix the synthesis text with `<|speaker:0|>`. See [Fish Audio's inference guide](https://speech.fish.audio/inference/).

Submit Fish jobs to core with `type=speech`, `model=fish-drama-3`, the reference file ID as `voice`, and its transcript as `voice_text`. The dedicated mode loads the checkpoint and serves one short chunk at a time through the internal job adapter. In the initial run on GB10, startup took about four minutes and the first cloned chunk took 40 seconds with a 41.3 GiB peak GPU allocation.
