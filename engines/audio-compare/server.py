"""Text-free acoustic subsequence matching of two original speech takes."""
import asyncio,base64,io,json,time
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers import AutoFeatureExtractor,Wav2Vec2BertModel
from fastapi import FastAPI,HTTPException
import uvicorn

app=FastAPI();lock=asyncio.Lock();model=None;extractor=None
@app.on_event("startup")
def load():
    global model,extractor
    torch.set_num_threads(8)
    extractor=AutoFeatureExtractor.from_pretrained("/model",local_files_only=True)
    model=Wav2Vec2BertModel.from_pretrained("/model",local_files_only=True,dtype=torch.bfloat16,
                                         attn_implementation="sdpa").to("cuda").eval()
@app.get("/health")
def health():return {"status":"ok"}
def decode(raw):
    a,sr=sf.read(io.BytesIO(base64.b64decode(raw,validate=True)),dtype="float32",always_2d=True)
    a=a.mean(axis=1)
    if len(a)/sr>30:raise ValueError("maximum 30 seconds per clip")
    if sr!=16000:
        g=gcd(sr,16000);a=resample_poly(a,16000//g,sr//g).astype(np.float32)
    return a
def encode(a):
    inputs=extractor(a,sampling_rate=16000,return_tensors="pt")
    inputs={k:v.to("cuda",dtype=torch.bfloat16 if torch.is_floating_point(v) else v.dtype) for k,v in inputs.items()}
    with torch.inference_mode():h=model(**inputs,output_hidden_states=True).hidden_states[12][0]
    return h.float().cpu().numpy()
def dtw(a,b):
    # Remove common speaker/channel component; retain changing phonetic structure.
    center=np.concatenate([a,b]).mean(axis=0,keepdims=True)
    a=a-center;b=b-center
    a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
    b/=np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-8)
    cost=1-a@b.T;n,m=cost.shape
    d=np.full((n+1,m+1),np.inf);d[0,:]=0
    prev=np.zeros((n+1,m+1),np.uint8)
    for i in range(1,n+1):
        for j in range(1,m+1):
            vals=[d[i-1,j-1],d[i-1,j]+.08,d[i,j-1]+.08]
            k=int(np.argmin(vals));d[i,j]=cost[i-1,j-1]+vals[k];prev[i,j]=k
    j=int(np.argmin(d[n,1:]))+1;end=j;i=n;path=[]
    while i>0 and j>0:
        path.append([i-1,j-1]);k=prev[i,j]
        if k==0:i-=1;j-=1
        elif k==1:i-=1
        else:j-=1
    return {"normalized_cost":float(d[n,end]/max(n,1)),"matched_start_frame":j,
            "matched_end_frame":end,"query_frames":n,"candidate_frames":m,"path_frames":len(path)}
def infer(body):
    parts=[p for msg in body["messages"] for p in (msg["content"] if isinstance(msg["content"],list) else [])
           if p.get("type")=="input_audio"]
    if len(parts)!=2:raise ValueError("exactly two native audio clips required: query then candidate")
    clips=[decode(p["input_audio"]["data"]) for p in parts]
    start=time.perf_counter();feat=[encode(a) for a in clips];result=dtw(*feat)
    frame_s=len(clips[1])/16000/len(feat[1])
    result.update({"matched_start_s":result["matched_start_frame"]*frame_s,
        "matched_end_s":result["matched_end_frame"]*frame_s,
        "query_duration_s":len(clips[0])/16000,"candidate_duration_s":len(clips[1])/16000,
        "inference_seconds":time.perf_counter()-start,
        "method":"w2v-BERT layer12, centered cosine, subsequence DTW",
        "warning":"similarity cost is not a calibrated probability or semantic correctness test"})
    return {"model":"w2vbert-take-compare","choices":[{"index":0,"message":{"role":"assistant",
      "content":json.dumps(result)},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0},
      "benchmark":result}
@app.post("/v1/chat/completions")
async def chat(body:dict):
    async with lock:
        try:return await asyncio.to_thread(infer,body)
        except ValueError as e:raise HTTPException(400,str(e))
if __name__=="__main__":uvicorn.run(app,host="0.0.0.0",port=8000)
