"""Local Telugu ASR for captions and reproducible transcript-based narration edits."""
import asyncio,base64,io,time
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI,HTTPException
from transformers import AutoModelForSpeechSeq2Seq,AutoProcessor
import uvicorn

app=FastAPI();lock=asyncio.Lock();model=None;processor=None
@app.on_event("startup")
def load():
    global model,processor
    model=AutoModelForSpeechSeq2Seq.from_pretrained("/model",local_files_only=True,dtype=torch.float16,
                device_map="cuda",attn_implementation="sdpa").eval()
    processor=AutoProcessor.from_pretrained("/model",local_files_only=True)
    # Older Telugu fine-tunes predate Whisper's language/task generation metadata.
    # Derive missing metadata from this model's own tokenizer; never edit weights.
    cfg=model.generation_config
    if not hasattr(cfg,"lang_to_id"):
        cfg.lang_to_id={"<|te|>":processor.tokenizer.convert_tokens_to_ids("<|te|>")}
    if not hasattr(cfg,"task_to_id"):
        cfg.task_to_id={t:processor.tokenizer.convert_tokens_to_ids("<|"+t+"|>")
                        for t in ("transcribe","translate")}
    if not hasattr(cfg,"no_timestamps_token_id"):
        cfg.no_timestamps_token_id=processor.tokenizer.convert_tokens_to_ids("<|notimestamps|>")
    cfg.is_multilingual=True
    cfg.use_cache=True
@app.get("/health")
def health():return {"status":"ok"}
def infer(body):
    audios=[p for m in body["messages"] for p in (m["content"] if isinstance(m["content"],list) else [])
            if p.get("type")=="input_audio"]
    if len(audios)!=1:raise ValueError("exactly one input_audio required")
    raw=base64.b64decode(audios[0]["input_audio"]["data"],validate=True)
    wav,sr=sf.read(io.BytesIO(raw),dtype="float32",always_2d=True);wav=wav.mean(axis=1)
    if sr!=16000 or len(wav)>30*sr:raise ValueError("16kHz audio, maximum 30 seconds")
    inputs=processor(wav,sampling_rate=sr,return_tensors="pt")
    feats=inputs.input_features.to("cuda",dtype=torch.float16)
    align=bool(body.get("audio_word_timestamps",False))
    start=time.perf_counter()
    if align:
        if not hasattr(model.generation_config,"alignment_heads"):
            if model.config.decoder_layers!=12:
                raise ValueError("alignment heads not configured for this model")
            # OpenAI Whisper-small generation_config alignment heads; base
            # architecture of this Telugu fine-tune (not a precision guarantee).
            model.generation_config.alignment_heads=[[5,3],[5,9],[8,0],[8,4],[8,7],[8,8],[9,0],[9,7],[9,9],[10,5]]
        model.set_attn_implementation("eager")
    with torch.inference_mode():
        tokens=model.generate(input_features=feats,language="te",task="transcribe",do_sample=False,
                              max_new_tokens=440, return_dict_in_generate=align,
                              return_token_timestamps=align)
    alignment=None
    if align:
        sequence=tokens["sequences"]
        text,alignment=processor.tokenizer._decode_asr(
            [{"tokens":sequence.cpu().numpy(),"token_timestamps":tokens["token_timestamps"].cpu().numpy()}],
            return_timestamps="word",return_language=False,time_precision=.02)
        model.set_attn_implementation("sdpa")
    else:
        sequence=tokens
        text=processor.batch_decode(tokens,skip_special_tokens=True)[0]
    return {"alignment":alignment,"object":"chat.completion","model":"whisper-telugu-audit",
      "choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":"stop"}],
      "usage":{"prompt_tokens":0,"completion_tokens":int(sequence.shape[1]),"total_tokens":int(sequence.shape[1])},
      "benchmark":{"inference_seconds":time.perf_counter()-start,"audio_seconds":len(wav)/sr}}
@app.post("/v1/chat/completions")
async def chat(body:dict):
    async with lock:
        try:return await asyncio.to_thread(infer,body)
        except ValueError as e:raise HTTPException(400,str(e))
if __name__=="__main__":uvicorn.run(app,host="0.0.0.0",port=8000)
