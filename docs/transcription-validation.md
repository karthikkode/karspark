# Transcription trial validation — 2026-11-09

Core r33 / ComfyUI r17 add Indic-Transcribe Core while retaining Fish r13 and the existing two modes.
The release is ready for the owner's trial on the tested envelope below. It is **not a claim of
error-free recognition, a model ranking, or validation of automatic destructive edits**.
Machine-readable results and per-clip reference/hypothesis pairs are in
[validation/2026-11-09-transcription.json](validation/2026-11-09-transcription.json).

## Checkpoint and runtime

- Model: `bodhan-ai/indic-transcribe-core@e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537`.
  The selected download is 4,891,351,704 bytes, including the 4,890,451,120-byte safetensors model,
  tokenizer/configuration, audited source and notices; duplicate NeMo weights were excluded.
- Weights stay read-only under `~/models/audio/indic-transcribe-core`. The implementation is copied
  into the built image; runtime downloads are disabled. GPU inference uses the upstream-default BF16.
- Float32 input, upstream torchaudio resampling and the 30-second silence boundaries are checked for
  exact equality against the pinned source. No PCM16 intermediate, repetition collapse or LLM rewrite
  is used. Missing EOS is an error, not an accepted partial transcript.
- 93 core tests cover existing service behavior plus ASR validation, ownership, atomic retry,
  HTTP/MCP/SDK paths, checkpoint identity, no partial success and decoding-limit rejection.
  The image passes eight CPU lifecycle/preprocessing checks, 31 graph/spec cases and three sampler
  continuation comparisons. Fish CPU lifecycle checks also pass during deployment.

## Recognition sample

The owner requested industry-standard recordings because private reference recordings were unavailable,
and will provide feedback during use. Selection was fixed before scoring: the first 25 test rows in
each FLEURS language configuration and the first 20 Telugu read-test rows in CS-FLEURS. No failed or
unfavorable sample was removed. All 70 jobs succeeded, representing **781.97 seconds** of human-read
audio. These are small subsets, not full benchmark runs or unseen production recordings.

| subset | clips | audio seconds | normalized WER | normalized CER |
|---|---:|---:|---:|---:|
| FLEURS English | 25 | 233.98 | 7.99% | 5.16% |
| FLEURS Telugu | 25 | 275.64 | 19.10% | 6.09% |
| CS-FLEURS Telugu–English read speech | 20 | 272.35 | 52.27%* | 43.09%* |

**The mixed-speech score is not directly comparable:** references keep English words in Latin script;
Core often renders them in Telugu script. That difference counts as substitutions in string scoring,
alongside actual recognition errors. No transliteration adjustment was made to improve the reported
score. Inspect the reference/hypothesis pairs and source audio when reviewing English spans. The
20 mixed clips are from the speaker `VSL`; they do not establish broad accent or speaker coverage.

Normalization is Unicode NFC, case folding, punctuation removal and whitespace collapse only. It does
not map digits to spoken numbers, rewrite words, translate or transliterate. WER/CER use aggregate edit
counts divided by aggregate reference lengths; CER counts Unicode code points including spaces, not
grapheme clusters. Raw scores and separate substitution/deletion/insertion counts are preserved in JSON.
Uppercase English output makes its case-sensitive raw WER particularly uninformative for recognition.

The sample contains real remaining errors: English names/spellings such as “Vichy” are not consistently
recognized; Telugu includes word-form and phrase differences. Empty anomaly flags did not detect all
these errors. Neither a successful job nor `quality.flags=[]` is a correctness assertion. Review
critical names, amounts, dates, negations and omissions for the downstream use.

Sources: [FLEURS mirror](https://huggingface.co/datasets/mteb/fleurs), revision
`c170aa8edef91f66587fc80354e143dfcc7aaaa6`, `en_us/test` and `te_in/test` (CC BY 4.0);
[CS-FLEURS](https://huggingface.co/datasets/byan/cs-fleurs), revision
`0cdbf166c5517ae4b6eb1c54248522eedec53017`, `read/test`, `tel-eng` (CC BY-NC 4.0).
CS-FLEURS is by Brian Yan and collaborators; the human-read subset was used, not synthetic MMS/XTTS.
Audio is not redistributed in this repository. Corpus overlap with model training is not excluded;
these are reproducible regression/trial samples, not proof of generalization.

## Live lifecycle and residency

| check | observed result |
|---|---|
| 275.64 s source, user pause/resume | 11 contiguous source chunks; two saved chunks unchanged during resume and in the final JSON; 12.37 s total active time across two attempts |
| cancellation | acknowledged after the active chunk, cancelled in one attempt; 2.26 s active time |
| truncated WAV | one clean failed attempt, `invalid or empty transcription audio`; no container restart |
| ASR → LTX | ASR worker evicted; 512×384, 2 s/24 fps video succeeded in 48.66 s active time |
| LTX → Fish | idle video family evicted; short narration succeeded in 19.10 s |
| Fish → ASR | English transcription succeeded in 7.06 s including preparation/reload |
| SDK and MCP | real authenticated requests succeeded; structured unreviewed quality metadata and native text returned |
| existing IndexTTS | default narrator speech still succeeded after the shared worker-manager change, 41.36 s |

An independent one-second logger sampled `/proc/meminfo` (`MemTotal − MemAvailable`) and the hottest
ACPI thermal zone across deployment, recognition and handoffs. The whole-box peak was **96.02 GiB**
of 121.69 GiB; hottest zone **67.8 C**. These include Fish residency and other box processes. Samples
can miss brief peaks and short jobs may have no individual sample. Container RAM caps are not CUDA
ceilings. Keep the clock cap and thermal guard; an hour-long input or hours of sustained use were not
tested here. The earlier content envelope/thermal incidents remain in [content-validation.md](content-validation.md).

Normal project admission is enabled for trial through `transcription_validated: true`; replacement
models/profiles must return to owner validation until reviewed. Outputs retain `quality.status=unreviewed`,
raw text and source windows. Word alignment, diarization, overlapping speakers, translation and
mixed-script Latin formatting are not added by this release. The final deployment/adoption and
container health checks are preserved in the JSON record.

The final normal deployment adopted both engine containers with their original IDs/start times,
restarted core, and completed a fresh transcription afterward. Content was ready with no queued or
running jobs, no blocked engines/switch error, no OOM flag and zero container restarts. Engine ports
remained loopback-only, and `gb10-clock-cap` was active. The temporary telemetry process was stopped
after verification; no benchmark worker or logger is left running outside core's engine lifecycle.
