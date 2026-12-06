# ComfyUI engine (FLUX.2, Qwen-Image-Layered, LTX-2.5, SeedVR2) + IndexTTS-2.5 speech + the karspark job adapter
# and pausable sampler nodes.
# CUDA comes from the PyTorch cu130 wheels; the driver from the NVIDIA container runtime.
FROM python:3.12-slim@sha256:cb33f7f771ecec2ef1225cf39b159591a040391bd73e4c01f00fdfc4c47611d2
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 git \
 && rm -rf /var/lib/apt/lists/*
# torch 2.13 + cu130 is what ran FLUX.2 on this GB10 before the wipe. pip picks the matching vision/audio.
RUN pip install --no-cache-dir torch==2.13.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
# Triton compiles its CUDA helper with a C compiler at first use (torch 2.13 runs Triton ops in the text
# encoders). Its own layer after torch so the torch layer stays cached.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
# ComfyUI source at a pinned tag, fetched on the laptop by scripts/build-images.sh (GitHub crawls from the Spark).
COPY .dl/comfyui.tar.gz /tmp/comfyui.tar.gz
RUN mkdir /opt/comfyui && tar -xzf /tmp/comfyui.tar.gz -C /opt/comfyui --strip-components=1 && rm /tmp/comfyui.tar.gz \
 && pip install --no-cache-dir -r /opt/comfyui/requirements.txt \
 && pip freeze > /opt/pip-freeze.txt
# IndexTTS-2.5 (speech) in its own venv: it pins transformers 4.52 and ComfyUI runs 5.x. The venv sees the
# system site packages, so it reuses the torch 2.13 cu130 above. Sources at a pinned commit, fetched on the
# laptop like ComfyUI's. The import at the end fails the build if a dependency is missing.
COPY .dl/indextts.tar.gz /tmp/indextts.tar.gz
COPY tts/requirements.txt /opt/tts/requirements.txt
RUN mkdir /opt/indextts && tar -xzf /tmp/indextts.tar.gz -C /opt/indextts --strip-components=1 && rm /tmp/indextts.tar.gz \
 && python3 -m venv --system-site-packages /opt/tts/venv \
 && /opt/tts/venv/bin/pip install --no-cache-dir -r /opt/tts/requirements.txt \
 && cd /opt/indextts && PYTHONPATH=/opt/indextts /opt/tts/venv/bin/python -c "import indextts.infer_v2_5, wetext" \
 && /opt/tts/venv/bin/pip freeze > /opt/tts/pip-freeze.txt
COPY extra_model_paths.yaml /opt/comfyui/extra_model_paths.yaml
COPY adapter /opt/adapter
COPY tts/worker.py /opt/tts/worker.py
COPY asr/requirements.txt /opt/asr/requirements.txt
RUN python3 -m venv --system-site-packages /opt/asr/venv \
 && /opt/asr/venv/bin/pip install --no-cache-dir -r /opt/asr/requirements.txt
# Pinned, reviewed model implementation copied from the approved checkpoint download, not runtime Hub code.
COPY .dl/indic-transcribe-core /opt/asr/upstream
COPY asr/worker.py /opt/asr/worker.py
# Speaker similarity (ECAPA-TDNN) in its own venv; the import fails the build if a dependency is missing.
COPY speaker/requirements.txt /opt/spk/requirements.txt
RUN python3 -m venv --system-site-packages /opt/spk/venv \
 && /opt/spk/venv/bin/pip install --no-cache-dir -r /opt/spk/requirements.txt \
 && /opt/spk/venv/bin/python -c "from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN; from speechbrain.lobes.features import Fbank; from speechbrain.processing.features import InputNormalization" \
 && /opt/spk/venv/bin/pip freeze > /opt/spk/pip-freeze.txt
COPY speaker/worker.py /opt/spk/worker.py
# Maya 2 Native runs in an on-demand worker and reuses the GB10 torch and Triton runtime.
COPY maya/requirements.txt /opt/maya/requirements.txt
RUN python3 -m venv --system-site-packages /opt/maya/venv \
 && /opt/maya/venv/bin/pip install --no-cache-dir -r /opt/maya/requirements.txt \
 && /opt/maya/venv/bin/pip freeze > /opt/maya/pip-freeze.txt
COPY .dl/maya2-native.tar.gz /tmp/maya2-native.tar.gz
COPY maya/ecapa-safetensors.patch /tmp/maya-ecapa-safetensors.patch
RUN echo '187a293063506e5573136c3ac7b42ee7433c84874bfff3f348a499c67b7e3f0a  /tmp/maya2-native.tar.gz' | sha256sum -c - \
 && mkdir /opt/maya/upstream \
 && tar -xzf /tmp/maya2-native.tar.gz -C /opt/maya/upstream --strip-components=1 \
 && git -C /opt/maya/upstream apply /tmp/maya-ecapa-safetensors.patch \
 && rm /tmp/maya2-native.tar.gz /tmp/maya-ecapa-safetensors.patch \
 && echo /opt/maya/upstream > /opt/maya/venv/lib/python3.12/site-packages/maya-upstream.pth \
 && HF_HUB_OFFLINE=1 /opt/maya/venv/bin/python -c "import torch, torchaudio, triton; from maya3 import Maya3TTS; from serve.fast_backbone import StaticBackbone; from serve.fast_codec import StaticMimi; from serve.fast_depth_kernels import add_ln; from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN; assert torch.version.cuda == '13.0'; assert triton.__version__ == '3.7.1'"
COPY maya/worker.py /opt/maya/worker.py
COPY karspark_nodes /opt/comfyui/custom_nodes/karspark_nodes
ENV PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
WORKDIR /opt/comfyui
ENTRYPOINT ["python3", "/opt/adapter/server.py"]
