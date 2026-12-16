# Build with the engines/ context. Keep the ComfyUI adapter's entrypoint and CUDA torch.
FROM karspark/comfyui:0.42.4-r28

# ACE-Music/ACE-Music-V1-Flash v0.1.1 at 73ec27d10620fcfb670c9ff6bc588b6a22bfd76e.
# Only the Python model package is used. No service, model fetch or runtime Hub code.
COPY ace-music-v1-flash/.dl/ace.tar.gz /tmp/ace.tar.gz
RUN echo '8c72115cb57ad843768c9123a1911d41e6e48cc17282a83ebc7852a3b30ae1e8  /tmp/ace.tar.gz' | sha256sum -c - \
 && mkdir -p /ace \
 && tar -xzf /tmp/ace.tar.gz -C /ace --strip-components=1 \
      ACE-Music-V1-Flash-73ec27d10620fcfb670c9ff6bc588b6a22bfd76e/acemusic \
      ACE-Music-V1-Flash-73ec27d10620fcfb670c9ff6bc588b6a22bfd76e/LICENSE \
 && rm /tmp/ace.tar.gz

# Flash's looped Qwen model uses the cache API from the release's Transformers lock.
# Keep that dependency isolated from ComfyUI. No vLLM, optional quantizers or CUDA builds.
RUN python3 -m venv --system-site-packages /ace/venv \
 && /ace/venv/bin/pip install --no-cache-dir --only-binary=:all: \
      transformers==5.20.2 tokenizers==0.23.3 huggingface-hub==2.5.0 safetensors==0.8.0 \
      loguru==0.8.0 soundfile==0.14.0 \
 && /ace/venv/bin/pip freeze > /ace/pip-freeze.txt
ENV ACE_MODEL_DIR=/models/audio/ace-music-v1-flash
# The portable sampler passes cache=, which 5.20.2 silently treats as an extra
# kwarg. Route the same DynamicCache through every token and both loop visits.
RUN cd /ace && sed -i 's/cache=None, \*\*kwargs/past_key_values=None, **kwargs/; s/^            cache=cache,/            past_key_values=past_key_values,/; s/, cache=cache, use_cache=/, past_key_values=cache, use_cache=/' acemusic/backend/pytorch/lm_transformers.py \
 && test "$(grep -c 'past_key_values=cache, use_cache=True' acemusic/backend/pytorch/lm_transformers.py)" = 2
COPY ace-music-v1-flash/run.py /ace/run.py
RUN cd /ace && /ace/venv/bin/python -c "import inspect, run, torch, acemusic.audio_output; from transformers import Qwen3_5ForCausalLM, DynamicCache; from acemusic.backend.pytorch import lm_transformers, dit, audio_decoder; assert torch.version.cuda; assert 'past_key_values' in inspect.signature(Qwen3_5ForCausalLM.forward).parameters; assert run.options({'prompt':'piano','duration':40,'seed':0})['lyrics'] == ''"
COPY ace-music-v1-flash/worker.py /ace/worker.py
COPY comfyui/adapter /opt/adapter

# Owner-only IndicF5 job. Pure Python additions use the existing CUDA Torch and
# audio libraries. No runtime downloads, Hugging Face remote code or engine port.
COPY indicf5/.dl /tmp/indicf5
COPY indicf5/runtime.sha256 indicf5/source.sha256 /tmp/indicf5/
RUN cd /tmp/indicf5 && sha256sum -c runtime.sha256 && sha256sum -c source.sha256 \
 && python3 -m venv --system-site-packages /opt/indicf5/venv \
 && /opt/indicf5/venv/bin/pip install --no-index --no-deps --no-cache-dir ./*.whl \
 && tar -xzf encodec-0.1.1.tar.gz -C /opt/indicf5 --strip-components=1 encodec-0.1.1/encodec encodec-0.1.1/LICENSE \
 && cp -r f5_tts README.md indic_decoder.py /opt/indicf5/ \
 && cd /opt/indicf5 && touch f5_tts/__init__.py f5_tts/model/__init__.py f5_tts/model/backbones/__init__.py \
 && sed -i '/^import jieba$/d; /^from pypinyin import/d; /^jieba.initialize()/d; /^print("Word segmentation/d' f5_tts/model/utils.py \
 && sed -i '/^from librosa.filters import/d' f5_tts/model/modules.py \
 && rm -r /tmp/indicf5
COPY indicf5/*.py /opt/indicf5/
RUN cd /opt/indicf5 && /opt/indicf5/venv/bin/python -c 'import backend, worker'
