"""Run a compatible group on the same model thread as individual Fish jobs."""

import torch
from fish_speech.models.text2semantic.fish_omni.batch_decode import LaneResult, generate_batch
from fish_speech.models.text2semantic.fish_omni.generate import (
    Drama3DecodeGraphs, build_drama3_prompt, generate_drama3,
)
from fish_speech.utils import set_seed


@torch.inference_mode()
def batch_worker(model, *, texts, seeds, reference_tokens, reference_texts, max_new_tokens, **sampling):
    results = []
    ready = []
    capacity = Drama3DecodeGraphs.graph_capacity(model)
    for text in texts:
        try:
            prompt = build_drama3_prompt(text, model.tokenizer, model.config, reference_texts, reference_tokens)
            if len(prompt) >= capacity:
                raise ValueError("prompt leaves no room for audio")
        except Exception as exc:
            results.append(exc)
        else:
            ready.append((len(results), prompt))
            results.append(None)
    if len(ready) == 4:
        model.decode_slots = 4
        try:
            return generate_batch(model, [prompt for _, prompt in ready], seeds,
                                  max_new_tokens=max_new_tokens, **sampling)
        finally:
            model.decode_slots = 1

    # A bad prompt must not prevent its valid peers from finishing.
    for lane, prompt in ready:
        try:
            set_seed(seeds[lane])
            frames, reason = generate_drama3(model, prompt,
                                             max_new_tokens=min(max_new_tokens, capacity - len(prompt)), **sampling)
            results[lane] = LaneResult(frames[:, 1:].T.contiguous(), reason, 0.0)
        except Exception as exc:
            results[lane] = exc
    return results
