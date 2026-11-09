# Reuses the tested ARM64 torch/cu130 runtime. No Docker socket or runtime downloads.
FROM karspark/comfyui:0.42.4-r15
RUN pip install --no-cache-dir soundfile==0.14.0 librosa==0.11.0 accelerate==1.12.0 fastapi==0.162.0 uvicorn==0.54.0 \
 && python3 -c "import soundfile, scipy, fastapi, uvicorn, librosa, accelerate"
COPY server.py /opt/audio-listener/server.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
WORKDIR /opt/audio-listener
ENTRYPOINT ["python3", "/opt/audio-listener/server.py"]
