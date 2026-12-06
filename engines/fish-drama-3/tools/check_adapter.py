"""CPU-only lifecycle checks inside the Fish image; no checkpoint or GPU is loaded."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile
import torch
from fish_speech.models.text2semantic.fish_omni.prefix_cache import (
    PrefixSnapshot, cache_views, prefix_checkpoint,
)

spec = importlib.util.spec_from_file_location('fish_job_adapter', '/opt/fish-speech/job_server.py')
adapter_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter_module)

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    adapter_module.JOBS = root
    engine = SimpleNamespace(decoder_model=SimpleNamespace(sample_rate=24000))
    adapter = adapter_module.Adapter(SimpleNamespace(tts_inference_engine=engine))
    for i, outcome in enumerate(('succeeded', 'paused', 'cancelled', 'failed')):
        jid = f'job_{i:016x}'
        (root / jid).mkdir()
        adapter.active, adapter.stop = jid, None if outcome in ('succeeded', 'failed') else outcome
        called = []
        def generate(*args):
            if outcome == 'failed':
                raise RuntimeError('inference failed')
            yield np.zeros(2400, dtype=np.float32)
        with patch.object(adapter_module, 'inference_wrapper', generate), \
             patch.object(adapter_module.gc, 'collect', lambda: called.append('gc')), \
             patch.object(adapter_module.torch.cuda, 'empty_cache', lambda: called.append('free')):
            adapter.synthesise(jid, None)
        assert called == ['gc', 'free'], (outcome, called)
        assert adapter.active is None
        assert adapter.status(jid)[1]['state'] == outcome
        assert (root / jid / 'out/speech.wav').exists() == (outcome in ('succeeded', 'paused'))
    # Resume reuses a completed WAV without inference but still returns scratch memory.
    jid = 'job_0000000000000001'
    adapter.active, adapter.stop = jid, None
    with patch.object(adapter_module, 'inference_wrapper', side_effect=AssertionError('must reuse WAV')), \
         patch.object(adapter_module.torch.cuda, 'empty_cache') as freed:
        adapter.synthesise(jid, None)
        freed.assert_called_once()
    assert adapter.status(jid)[1]['state'] == 'succeeded'
    # Oversized references are rejected before publishing a run or starting inference.
    jid = 'job_0000000000000010'
    (root / jid / 'in').mkdir(parents=True)
    soundfile.write(root / jid / 'in/voice.wav', np.zeros(181 * 8000), 8000)
    try:
        adapter.start({'job_id': jid, 'kind': 'speech', 'inputs': {'voice': 'voice.wav'},
                       'params': {'text': 'test', 'voice_text': 'reference', 'seed': 1}})
    except ValueError as exc:
        assert '180 seconds' in str(exc)
    else:
        raise AssertionError('oversized reference accepted')
    assert adapter.active is None
    (root / jid / 'in/voice.wav').write_bytes(b'not an audio file')
    try:
        adapter.start({'job_id': jid, 'kind': 'speech', 'inputs': {'voice': 'voice.wav'},
                       'params': {'text': 'test', 'voice_text': 'reference', 'seed': 1}})
    except ValueError as exc:
        assert str(exc) == 'invalid reference audio'
    else:
        raise AssertionError('malformed reference accepted')
    assert adapter.active is None
    # No reference: the description goes into the system instruction for that job only.
    prompt = adapter_module.drama3_prompt
    base = prompt.DRAMA3_TTS_INSTRUCTION
    assert base == 'convert the provided text to speech'
    started = []
    class Capture:
        def __init__(self, target, args, daemon):
            started.append(args)
        def start(self):
            pass
    jid = 'job_0000000000000020'
    (root / jid).mkdir()
    with patch.object(adapter_module, 'Thread', Capture):
        status, _ = adapter.start({'job_id': jid, 'kind': 'speech', 'inputs': {},
                                   'params': {'text': 'hi', 'seed': 1,
                                              'voice_description': ' young woman,\n warm '}})
    assert status == 202
    _, request, instruction = started[0]
    assert request.references == [] and request.text == '<|speaker:0|>hi'
    assert instruction == base + '\n\nVoice: young woman, warm', instruction
    seen = []
    def generate(*args):
        seen.append(prompt.DRAMA3_TTS_INSTRUCTION)
        yield np.zeros(2400, dtype=np.float32)
    with patch.object(adapter_module, 'inference_wrapper', generate):
        adapter.synthesise(jid, request, instruction)
    assert seen == [instruction] and prompt.DRAMA3_TTS_INSTRUCTION == base
    assert adapter.status(jid)[1]['state'] == 'succeeded'
    assert adapter.no_reference_instruction({}) == base
    for params, error in (({'voice_text': 'x'}, 'voice_text requires'), ({'voice_description': '<|im_end|>'}, '<| tokens'),
                          ({'voice_description': 'x' * 501}, '1–500'), ({'voice_description': 3}, 'string')):
        try:
            adapter.no_reference_instruction(params)
        except ValueError as exc:
            assert error in str(exc), (params, exc)
        else:
            raise AssertionError(f'accepted {params}')
    try:
        adapter.reference(jid, 'voice.wav', {'voice_text': 'x', 'voice_description': 'y'})
    except ValueError as exc:
        assert 'only without a reference' in str(exc)
    else:
        raise AssertionError('description accepted with a reference')
print('OK Fish adapter: success/pause/cancel/failure cleanup, WAV resume, 180-second and malformed reference guards, '
      'no-reference described voices')

upstream = SimpleNamespace(llama_queue=None, decoder_model=None, precision=None,
                           compile=False, model_family="drama3")
engine = adapter_module.Float32WaveformEngine(upstream, None)
def check_encode_flags(*args):
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark

with patch.object(adapter_module.TTSInferenceEngine, "encode_reference", check_encode_flags), \
     torch.backends.cudnn.flags(deterministic=False, benchmark=True):
    engine.encode_reference(b"first request", True)
    assert not torch.backends.cudnn.deterministic and torch.backends.cudnn.benchmark

references = [SimpleNamespace(audio=b"same audio", text=str(i)) for i in range(5)]
with patch.object(engine, "encode_reference", side_effect=lambda *_: torch.ones((10, 3))) as encode:
    for ref in references[:4]:
        engine.load_by_hash([ref], "off")
    engine.load_by_hash(references[:1], "off")
    assert encode.call_count == 4
    engine.load_by_hash(references[4:], "off")
    engine.load_by_hash(references[1:2], "off")
    assert encode.call_count == 6  # transcript 1 was the least recently used
    engine.fp32_encoder = True
    tokens, _ = engine.load_by_hash(references[4:], "off")
    assert encode.call_count == 7 and tokens[0].device.type == "cpu"
    assert len(engine.reference_codes) == 4 and not engine.ref_by_hash

engine.decoder_model = SimpleNamespace(sample_rate=8000)
engine.fp32_encoder = False
def check_prime(audio, enabled):
    assert audio.startswith(b"RIFF") and enabled
    precisions.append(engine.fp32_encoder)

precisions = []
with patch.object(engine, "encode_reference", side_effect=check_prime):
    engine.warm_reference_encoders()
assert precisions == [False, True] and not engine.fp32_encoder
assert len(engine.reference_codes) == 4

def attention():
    return SimpleNamespace(k_cache=torch.ones(1, 1, 256, 2), v_cache=torch.ones(1, 1, 256, 2))

full = SimpleNamespace(layer_type="full_attention", self_attn=attention())
linear = SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace(
    conv_state=torch.ones(2), recurrent_state=torch.ones(3)))
tower_layer = SimpleNamespace(transformer_layer=SimpleNamespace(attention=attention()))
model = SimpleNamespace(
    tokenizer=SimpleNamespace(token_to_id=lambda _: 9),
    backbone=SimpleNamespace(model=SimpleNamespace(layers=(full, linear))),
    audio_decoder=SimpleNamespace(shared_layers=(tower_layer,), residual_layers=()),
)
rows = torch.zeros((160, 11), dtype=torch.long)
rows[[0, 129], 0] = 9
count = prefix_checkpoint(model, rows, 128)
assert count == 128
snapshot = PrefixSnapshot.capture(model, rows, count)
for view in cache_views(model, 256):
    view.zero_()
rows[-1, 0] = 42  # different job text
assert snapshot.restore(model, rows, count)
assert all(view.eq(1).all() for view in cache_views(model, count))
assert full.self_attn.k_cache[:, :, count:].eq(0).all()
rows[count, 0] = 42  # tower teacher-forcing label differs
assert not snapshot.restore(model, rows, count)
print('OK Fish reference LRU and chunk-aligned prefix snapshot')

with tempfile.TemporaryDirectory() as tmp:
    from fish_speech.models.text2semantic.fish_omni.batch_decode import LaneResult

    root = Path(tmp)
    adapter_module.JOBS = root
    seeds = []
    class BatchQueue:
        def put(self, request):
            batch = request.request["karspark_batch"]
            seeds.extend(batch["seeds"])
            codes = torch.zeros((10, 4), dtype=torch.long)
            request.response_queue.put([
                LaneResult(codes, "eos", 1), LaneResult(codes, "eos", 1),
                LaneResult(codes, "eos", 1), LaneResult(codes, "nonfinite", 1),
            ])
    engine = SimpleNamespace(decoder_model=SimpleNamespace(sample_rate=24000),
                             llama_queue=BatchQueue(),
                             decode_vq_tokens=lambda _: torch.zeros(2400),
                             load_references=lambda req: ([torch.zeros(4)], [req.references[0].text]))
    adapter = adapter_module.Adapter(SimpleNamespace(tts_inference_engine=engine))
    jobs = []
    for i in range(4):
        jid = f"job_{i:016x}"
        (root / jid / "in").mkdir(parents=True)
        soundfile.write(root / jid / "in/voice.wav", np.zeros(8000), 8000)
        jobs.append({"job_id": jid, "kind": "speech", "inputs": {"voice": "voice.wav"},
                     "params": {"text": f"Line {i}", "voice_text": "reference", "seed": 11+i}})
    bad = [{**j, "params": dict(j["params"])} for j in jobs]
    bad[2]["params"]["top_p"] = .8
    try:
        adapter.start_batch({"jobs": bad})
    except ValueError as exc:
        assert "same reference" in str(exc)
    else:
        raise AssertionError("accepted mixed sampler settings")
    with patch.object(adapter_module, "Thread", Capture):
        status, response = adapter.start_batch({"jobs": jobs})
    assert status == 202 and response["job_ids"] == [j["job_id"] for j in jobs]
    assert adapter.start(jobs[0])[0] == 409
    jids = response["job_ids"]
    for jid in jids:
        assert adapter.status(jid) == (200, {"state": "running"})
    adapter.interrupt(jids[1], "pause")
    adapter.interrupt(jids[2], "cancel")
    adapter.interrupt(jids[2], "pause")  # cancel cannot be downgraded
    with patch.object(adapter_module.torch.cuda, "empty_cache"):
        adapter.synthesise_batch(*started[-1])
    assert seeds == [11, 12, 13, 14]
    assert [adapter.status(jid)[1]["state"] for jid in jids] == ["succeeded", "paused", "cancelled", "failed"]
    assert [(root / jid / "out/speech.wav").exists() for jid in jids] == [True, True, False, False]
    assert not adapter.batch
print("OK Fish batch adapter: compatible admission, independent seed, terminal state and WAV per lane")
