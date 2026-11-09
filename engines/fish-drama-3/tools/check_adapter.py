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
print('OK Fish adapter: success/pause/cancel/failure cleanup, WAV resume, 180-second and malformed reference guards')
