"""Voice engine: Parakeet ASR (streaming partials) + Kokoro TTS (streamed).

One container, one recipe (karspark allows one media engine per mode).
Weights live under /models/audio (mounted read-only, HF offline):
  parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo
  kokoro/config.json, kokoro/kokoro-v1_0.pth, kokoro/voices/*.pt

API (internal, loopback via karspark-core):
  GET  /health          {ok, asr_loaded, tts_loaded, device}
  WS   /asr/stream      binary 16 kHz mono int16 PCM in;
                        {"type":"partial"|"final","text":...} out.
                        Send text {"type":"end"} for the final transcript.
  POST /tts/stream      {"text","voice"} -> chunked WAV (24 kHz), one chunk
                        per sentence so first audio starts early.
"""
import io
import os
import re
import struct
import tempfile
import time
import wave

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

MODELS = os.environ.get("VOICE_MODELS_DIR", "/models")
VOICES = {
    "us-female": ("a", "af_heart"),
    "us-male": ("a", "am_michael"),
    "uk-female": ("b", "bf_emma"),
    "uk-male": ("b", "bm_george"),
}

app = FastAPI(title="karspark-voice")
_state: dict = {"asr": None, "tts": {}, "device": "cpu"}


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_asr():
    if _state["asr"] is not None:
        return _state["asr"]
    import nemo.collections.asr as nemo_asr

    path = os.path.join(MODELS, "audio", "parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2.nemo")
    model = nemo_asr.models.ASRModel.restore_from(path)
    if _state["device"] == "cuda":
        model = model.cuda()
    model.eval()
    _state["asr"] = model
    return model


def load_tts(lang: str):
    if lang in _state["tts"]:
        return _state["tts"][lang]
    from kokoro import KModel, KPipeline

    base = os.path.join(MODELS, "audio", "kokoro")
    model = KModel(
        repo_id="hexgrad/Kokoro-82M",
        config=os.path.join(base, "config.json"),
        model=os.path.join(base, "kokoro-v1_0.pth"),
    )
    if _state["device"] == "cuda":
        model = model.cuda()
    pipe = KPipeline(lang_code=lang, model=model)
    _state["tts"][lang] = pipe
    return pipe


def transcribe_pcm(pcm: bytes) -> str:
    model = load_asr()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
        with wave.open(f, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm)
        f.flush()
        out = model.transcribe([f.name])
    first = out[0] if out else ""
    return getattr(first, "text", str(first)).strip()


def _wav_bytes(samples, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        frames = b"".join(struct.pack("<h", max(-32767, min(32767, int(s * 32767)))) for s in samples)
        w.writeframes(frames)
    return buf.getvalue()


@app.on_event("startup")
def _startup() -> None:
    _state["device"] = _device()
    try:
        load_asr()
    except Exception as exc:
        print(f"ASR load failed: {exc}", flush=True)
    try:
        load_tts("a")
    except Exception as exc:
        print(f"TTS load failed: {exc}", flush=True)


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "asr_loaded": _state["asr"] is not None,
        "tts_loaded": bool(_state["tts"]),
        "device": _state["device"],
    }


@app.websocket("/asr/stream")
async def asr_stream(ws: WebSocket) -> None:
    await ws.accept()
    pcm = bytearray()
    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes"):
                pcm += msg["bytes"]
                # Partial: re-decode the growing buffer (plan: ~300 ms cadence
                # is driven by the client sending chunks; decode each chunk).
                if len(pcm) >= 16000:  # at least 0.5 s before first partial
                    text = transcribe_pcm(bytes(pcm))
                    await ws.send_json({"type": "partial", "text": text})
            elif msg.get("text"):
                import json

                try:
                    kind = json.loads(msg["text"]).get("type")
                except Exception:
                    kind = None
                if kind == "end":
                    text = transcribe_pcm(bytes(pcm)) if pcm else ""
                    await ws.send_json({"type": "final", "text": text})
                    return
    except WebSocketDisconnect:
        return


@app.post("/tts/stream")
def tts_stream(payload: dict):
    text = (payload.get("text") or "").strip()
    voice_name = payload.get("voice") or "us-female"
    lang, voice = VOICES.get(voice_name, VOICES["us-female"])
    # Load the voice pack from the mounted weights, never the HF cache.
    local_voice = os.path.join(MODELS, "audio", "kokoro", "voices", f"{voice}.pt")
    if os.path.isfile(local_voice):
        voice = local_voice
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()] or [text]

    def gen():
        pipe = load_tts(lang)
        for sentence in sentences:
            started = time.time()
            for _graphemes, _phonemes, audio in pipe(sentence, voice=voice):
                samples = audio.tolist() if hasattr(audio, "tolist") else list(audio)
                yield _wav_bytes(samples)
            print(f"tts sentence in {time.time() - started:.2f}s", flush=True)

    return StreamingResponse(gen(), media_type="audio/wav")
