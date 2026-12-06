"""Offline paired audio benchmark. Only the artifacts directory is writable."""

import gc
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile
import torch
from fish_speech.models.text2semantic.fish_omni import batch_decode as batch_module
from fish_speech.models.text2semantic.fish_omni import generate as single_module
from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.text2semantic.fish_omni.batch_decode import BatchDecodeGraphs, generate_batch
from fish_speech.models.text2semantic.fish_omni.generate import (
    Drama3DecodeGraphs, build_drama3_prompt, generate_drama3,
)
from fish_speech.models.text2semantic.inference import init_model, load_codec_model
from fish_speech.utils import set_seed
from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest
from loguru import logger

from job_server import Float32WaveformEngine, SAMPLING_DEFAULTS

GIB = 2**30
ROOT = Path("/artifacts")
SEED = 11
MAX_NEW_TOKENS = 2048


def active_clock():
    """The supervisor may freeze only this test container when live work arrives.

    Both clocks share Spark's monotonic time. Completed pause intervals are
    appended before the supervisor unfreezes the benchmark.
    """
    now = time.perf_counter()
    try:
        intervals = (ROOT / "pauses.tsv").read_text().splitlines()
    except FileNotFoundError:
        return now
    return now - sum(max(0.0, min(float(b), now) - float(a))
                     for a, b in (line.split() for line in intervals if line.strip()))


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def memory():
    return dict(allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                reserved_gib=torch.cuda.max_memory_reserved() / GIB)


def release_transients():
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    # Keep model-local benchmark timers aligned with the optional supervisor.
    single_module.time = batch_module.time = SimpleNamespace(perf_counter=active_clock)
    torch.cuda.set_per_process_memory_fraction(float(os.getenv("FISH_BENCH_CUDA_FRACTION", ".46")))
    inputs = Path("/inputs")
    chunks = json.loads((inputs / "chunks.json").read_text())[:12]
    assert len(chunks) == 12 and all(1 <= len(row["text"]) <= 700 for row in chunks)
    stem = "Karthik_english_sample_reels"
    transcript = (inputs / f"{stem}.txt").read_text().strip()
    reference = ServeReferenceAudio(audio=(inputs / f"{stem}.wav").read_bytes(), text=transcript, speaker=0)
    torch.cuda.reset_peak_memory_stats()
    model, _ = init_model("/model", "cuda:0", torch.bfloat16, compile=False, reference_sampling="argmax")
    codec = load_codec_model("/model/codec.pth", model.device, torch.bfloat16)
    waveform = load_codec_model("/model/codec.pth", model.device, torch.float32)
    engine = Float32WaveformEngine(TTSInferenceEngine(None, codec, torch.bfloat16, compile=False, model_family="drama3"), waveform)
    engine.warm_reference_encoders()
    release_transients()
    logger.info("Checkpoint and codec startup memory: {}", memory())

    # Align startup with r17, including its no-reference generation warm-up.
    warm = build_drama3_prompt("Hello world.", model.tokenizer, model.config)
    warm_settings = engine.resolve_sampling(ServeTTSRequest(text="Hello world.", format="wav"))
    warm_settings.pop("repetition_penalty", None)
    if os.getenv("FISH_BENCH_WIDTHS") == "4":
        warm_settings["max_new_tokens"] = 48  # r17 baseline already collected
    frames, _ = generate_drama3(model, warm, **warm_settings)
    if len(frames):
        engine.decode_vq_tokens(frames[:, 1:].T.contiguous())
    release_transients()

    work = [(row["id"], ServeTTSRequest(text="<|speaker:0|>" + row["text"], references=[reference],
                                       seed=SEED, single_chunk=True, max_new_tokens=MAX_NEW_TOKENS,
                                       **SAMPLING_DEFAULTS)) for row in chunks]
    for width in map(int, os.getenv("FISH_BENCH_WIDTHS", "1,4").split(",")):
        if width not in (1, 4):
            raise ValueError("benchmark widths must be 1 or 4")
        directory = ROOT / f"b{width}"
        directory.mkdir(exist_ok=True)
        model.decode_slots = width
        model.prefix_snapshot = None
        engine.reference_codes.clear()
        torch.cuda.reset_peak_memory_stats()
        before = active_clock()
        if width == 4:
            BatchDecodeGraphs.for_batch(model, width)
        else:
            assert Drama3DecodeGraphs.for_model(model, Drama3DecodeGraphs.graph_capacity(model)) is not None
        torch.cuda.synchronize()
        setup_s = active_clock() - before
        setup_memory = memory()
        release_transients()
        torch.cuda.reset_peak_memory_stats()

        def prepare(req):
            tokens, texts = engine.load_references(req)
            prompt = build_drama3_prompt(req.text, model.tokenizer, model.config, texts, tokens)
            return prompt

        rows, groups = [], []
        for offset in range(0, len(work), width):
            group = work[offset:offset + width]
            group_start = active_clock()
            wall_start = time.perf_counter()
            prompts = [prepare(req) for _, req in group]
            if width == 1:
                set_seed(SEED)
                timings = []
                def observe(message):
                    msg = message.record["message"]
                    if msg.startswith("Drama 3 decode:"):
                        timings.append(float(msg.split(" in ", 1)[1].split("s ", 1)[0]))
                listener = logger.add(observe, filter="fish_speech.models.text2semantic.fish_omni.generate")
                try:
                    frames, finish = generate_drama3(model, prompts[0], max_new_tokens=MAX_NEW_TOKENS,
                                                     **SAMPLING_DEFAULTS)
                finally:
                    logger.remove(listener)
                results = [(frames[:, 1:].T.contiguous(), finish, timings[0])]
            else:
                results = [(lane.codes, lane.finish_reason, lane.decode_s)
                           for lane in generate_batch(model, prompts, [SEED] * width,
                                                      max_new_tokens=MAX_NEW_TOKENS, **SAMPLING_DEFAULTS)]

            for (label, _), prompt, (codes, finish, decode_s) in zip(group, prompts, results, strict=True):
                row = dict(id=label, prompt_rows=len(prompt), frames=codes.shape[-1],
                           finish=finish, decode_s=decode_s)
                if finish != "nonfinite" and codes.shape[-1]:
                    samples = engine.decode_vq_tokens(codes).float().cpu().numpy()
                    row["duration_s"] = len(samples) / codec.sample_rate
                    row["pcm_out_of_range"] = int(np.count_nonzero(np.abs(samples) >= 1))
                    row["waveform_finite"] = bool(np.isfinite(samples).all())
                    if row["waveform_finite"]:
                        soundfile.write(directory / f"{label}.part", samples, codec.sample_rate,
                                        format="WAV", subtype="PCM_16")
                        (directory / f"{label}.part").replace(directory / f"{label}.wav")
                rows.append(row)
                logger.info("b{} {}", width, row)
                release_transients()
            group_s = active_clock() - group_start
            tail = rows[-len(group):]
            groups.append(dict(wall_s=group_s, elapsed_s=time.perf_counter() - wall_start,
                               frames=sum(row["frames"] for row in tail),
                               decode_s=max(row["decode_s"] for row in tail)))
            report = dict(width=width, seed=SEED, settings=SAMPLING_DEFAULTS, setup_s=setup_s,
                          setup_memory=setup_memory, **memory(), groups=groups, rows=rows,
                          wall_s=sum(group["wall_s"] for group in groups),
                          elapsed_s=sum(group["elapsed_s"] for group in groups))
            atomic_json(directory / "metrics.json", report)
            logger.info("b{} group {} wall {:.2f}s, memory {}", width, offset // width + 1, group_s, memory())


if __name__ == "__main__":
    main()
