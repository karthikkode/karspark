"""Native-audio inference behind core; never synthesizes or rewrites source audio."""
import asyncio
import base64
import io
import os
import time

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from scipy.signal import resample_poly
from transformers import AutoModelForImageTextToText, AutoProcessor
from math import gcd

app = FastAPI()
lock = asyncio.Lock()
model = None
processor = None
MODEL = os.environ.get("AUDIO_MODEL_DIR", "/model")
PUBLIC_NAME = os.environ.get("AUDIO_MODEL_NAME", "gemma4-12b-listener")


@app.on_event("startup")
def load():
    global model, processor
    torch.set_num_threads(8)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map="cuda", attn_implementation="sdpa")
    model.eval()
    print("audio listener loaded", flush=True)


@app.get("/health")
def health():
    return {"status": "ok", "loaded": model is not None}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": PUBLIC_NAME, "object": "model"}]}


class Chat(BaseModel):
    model: str
    messages: list[dict]
    max_tokens: int = 4096
    stream: bool = False


def infer(body):
    messages = []
    seconds = 0.0
    for msg in body.messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            messages.append({"role": msg["role"], "content": [{"type": "text", "text": content}]})
            continue
        parts = []
        for item in content:
            if item["type"] == "text":
                parts.append(item)
            elif item["type"] == "input_audio":
                raw = base64.b64decode(item["input_audio"]["data"], validate=True)
                if len(raw) > 12_000_000:
                    raise ValueError("analysis audio exceeds 12 MB")
                wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                wav = wav.mean(axis=1)
                seconds += len(wav) / sr
                if seconds > 29.5:
                    raise ValueError("maximum combined analysis audio is 29.5 seconds")
                if sr != 16000:
                    g = gcd(sr, 16000)
                    wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
                parts.append({"type": "audio", "audio": wav})
            else:
                raise ValueError("only text and input_audio parts are supported")
        messages.append({"role": msg["role"], "content": parts})
    if not seconds:
        raise ValueError("a native input_audio part is required; general text work belongs to the driver")
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt", enable_thinking=False)
    inputs = inputs.to(model.device)
    inputs = {k: (v.to(dtype=torch.bfloat16) if torch.is_floating_point(v) else v)
              for k, v in inputs.items()}
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=min(body.max_tokens, 6000),
                                do_sample=False)
    n = inputs["input_ids"].shape[1]
    result = processor.decode(output[0][n:], skip_special_tokens=True)
    elapsed = time.perf_counter() - start
    return {"id": "audio-" + str(time.time_ns()), "object": "chat.completion",
            "model": PUBLIC_NAME,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result},
                         "finish_reason": "length" if len(output[0]) - n >= body.max_tokens else "stop"}],
            "usage": {"prompt_tokens": n, "completion_tokens": len(output[0]) - n,
                      "total_tokens": len(output[0])},
            "benchmark": {"audio_seconds": seconds, "inference_seconds": elapsed,
                          "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}}


@app.post("/v1/chat/completions")
async def chat(body: Chat):
    if body.stream:
        raise HTTPException(400, "use stream=false for bounded native-audio analysis")
    async with lock:
        try:
            return await asyncio.to_thread(infer, body)
        except ValueError as e:
            raise HTTPException(400, str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
