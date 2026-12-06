"""Loopback job adapter for one short Drama 3 narration chunk per core job."""

import gc
import io
import json
import os
from queue import Queue
from collections import OrderedDict
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from threading import Lock, Thread

import soundfile
import torch
from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.text2semantic.fish_omni import generate as drama3_prompt
from fish_speech.models.text2semantic.inference import GenerateRequest, decode_to_audio, load_codec_model
from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest
from loguru import logger
from tools.server.inference import inference_wrapper
from tools.server.model_manager import ModelManager


JOBS = Path("/jobs")
JOB_ID = r"job_[0-9a-f]{16}"
MAX_REFERENCE_SECONDS = 180
REFERENCE_CACHE_ENTRIES = 4
SAMPLING_DEFAULTS = {"temperature": 0.7, "top_p": 1.0, "top_k": 0, "epsilon_cutoff": 0.001}
MAX_DESCRIPTION_CHARS = 500
# Upstream's no-reference system turn. Drama 3 casts voices from text descriptions held in the system turn
# (technical report, section 3 and appendix B); upstream's serving API exposes no field for it.
TTS_INSTRUCTION = drama3_prompt.DRAMA3_TTS_INSTRUCTION


def described_instruction(description):
    """The system instruction for a no-reference job, with an optional voice description."""
    return f"{TTS_INSTRUCTION}\n\nVoice: {description}" if description else TTS_INSTRUCTION


class Float32WaveformEngine(TTSInferenceEngine):
    def __init__(self, engine, waveform_codec):
        super().__init__(
            llama_queue=engine.llama_queue,
            decoder_model=engine.decoder_model,
            precision=engine.precision,
            compile=engine.compile,
            model_family=engine.model_family,
        )
        self.waveform_codec = waveform_codec
        self.fp32_encoder = False
        self.reference_codes = OrderedDict()

    def load_by_hash(self, references, use_cache):
        # Upstream also stores results when use_cache="off". Bypass its unbounded
        # hash table and retain just the small CPU token tensors.
        tokens = []
        transcripts = []
        for ref in references:
            key = (sha256(ref.audio).digest(), ref.text, self.fp32_encoder)
            if key in self.reference_codes:
                codes = self.reference_codes[key]
                self.reference_codes.move_to_end(key)
                logger.info("Drama 3 reference encode cache hit")
            else:
                codes = self.encode_reference(ref.audio, True).cpu().contiguous()
                self.reference_codes[key] = codes
                if len(self.reference_codes) > REFERENCE_CACHE_ENTRIES:
                    self.reference_codes.popitem(last=False)
            tokens.append(codes)
            transcripts.append(ref.text)
        return tokens, transcripts

    def encode_reference(self, reference_audio, enable_reference_audio):
        if not self.fp32_encoder:
            # Upstream sets these cuDNN flags after encoding. Match a warmed
            # seeded request even on the first encode after an engine restart.
            with torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=False,
                deterministic=True,
                allow_tf32=torch.backends.cudnn.allow_tf32,
            ):
                return super().encode_reference(reference_audio, enable_reference_audio)
        codec = self.decoder_model
        self.decoder_model = self.waveform_codec
        try:
            with torch.autocast("cuda", enabled=False), torch.backends.cudnn.flags(allow_tf32=False):
                return super().encode_reference(reference_audio, enable_reference_audio)
        finally:
            self.decoder_model = codec

    def decode_vq_tokens(self, codes):
        # Upstream wraps this call in BF16 autocast. The waveform needs FP32.
        with torch.autocast("cuda", enabled=False), torch.backends.cudnn.flags(allow_tf32=False):
            return decode_to_audio(codes.to(self.waveform_codec.device), self.waveform_codec)

    @torch.inference_mode()
    def warm_reference_encoders(self):
        # On GB10 the first DAC encode can return different codes from later
        # encodes of the same audio. Prime each precision without caching it.
        sample_rate = self.decoder_model.sample_rate
        sample = io.BytesIO()
        soundfile.write(sample, torch.zeros(sample_rate).numpy(), sample_rate, format="WAV")
        try:
            self.encode_reference(sample.getvalue(), True)
            self.fp32_encoder = True
            self.encode_reference(sample.getvalue(), True)
        finally:
            self.fp32_encoder = False


class FishModelManager(ModelManager):
    def warm_up(self, engine):
        # Keep the original codec for reference encoding and load a separate
        # FP32 copy for waveform generation so the voice prompt stays identical.
        waveform_codec = load_codec_model("/model/codec.pth", self.device, torch.float32)
        self.tts_inference_engine = Float32WaveformEngine(engine, waveform_codec)
        self.tts_inference_engine.warm_reference_encoders()
        super().warm_up(self.tts_inference_engine)


class Adapter:
    def __init__(self, manager):
        self.manager = manager
        self.lock = Lock()
        self.active = None
        self.stop = None
        self.batch = {}

    def request_for(self, body):
        job = body["job_id"]
        if not re.fullmatch(JOB_ID, job) or body["kind"] != "speech":
            raise ValueError("expected a core speech job")
        params = body["params"]
        text = params["text"]
        if not 1 <= len(text) <= 700:
            raise ValueError("Drama 3 requires 1–700 characters per job")
        sampling = {name: default if params.get(name) is None else params[name] for name, default in SAMPLING_DEFAULTS.items()}
        voice = (body.get("inputs") or {}).get("voice")
        if voice is None:
            references, instruction = [], self.no_reference_instruction(params)
        else:
            references, instruction = [self.reference(job, voice, params)], None
        request = ServeTTSRequest(
            text="<|speaker:0|>" + text,
            references=references,
            seed=params["seed"],
            single_chunk=True,
            max_new_tokens=2048,
            **sampling,
        )
        return job, request, instruction, bool(params.get("fp32_encoder"))

    def start(self, body):
        job, request, instruction, fp32 = self.request_for(body)
        with self.lock:
            if self.active is not None or self.batch:
                return 409, {"error": {"message": "a speech job is already running"}}
            self.active, self.stop = job, None
            self.manager.tts_inference_engine.fp32_encoder = fp32
            Thread(target=self.synthesise, args=(job, request, instruction), daemon=True).start()
        return 202, {"job_id": job}

    def start_batch(self, body):
        jobs = body["jobs"]
        if not isinstance(jobs, list) or len(jobs) != 4:
            raise ValueError("expected four core speech jobs")
        items = [self.request_for(row) for row in jobs]
        if len({row[0] for row in items}) != len(items):
            raise ValueError("duplicate job in speech batch")
        _, first, _, fp32 = items[0]
        if not first.references or any(
            req.references != first.references or any(getattr(req, name) != getattr(first, name)
                                                       for name in SAMPLING_DEFAULTS)
            or precision != fp32 for _, req, _, precision in items
        ):
            raise ValueError("speech batch requires the same reference, transcript and sampling settings")
        if any((JOBS / job / "out/speech.wav").exists() for job, *_ in items):
            raise ValueError("existing outputs must be resumed as individual jobs")
        with self.lock:
            if self.active is not None or self.batch:
                return 409, {"error": {"message": "a speech job is already running"}}
            self.batch = {job: None for job, *_ in items}
            self.manager.tts_inference_engine.fp32_encoder = fp32
            Thread(target=self.synthesise_batch, args=(items,), daemon=True).start()
        return 202, {"job_ids": [job for job, *_ in items]}

    def synthesise_batch(self, items):
        engine = self.manager.tts_inference_engine
        results = {}
        try:
            req = items[0][1]
            with torch.inference_mode():
                tokens, texts = engine.load_references(req)
            sampling = {name: getattr(req, name) for name in SAMPLING_DEFAULTS}
            response = Queue()
            engine.llama_queue.put(GenerateRequest(request={"karspark_batch": {
                "texts": [row[1].text for row in items],
                "seeds": [row[1].seed for row in items],
                "reference_tokens": tokens, "reference_texts": texts,
                "max_new_tokens": req.max_new_tokens, **sampling,
            }}, response_queue=response))
            lanes = response.get()
            if isinstance(lanes, Exception):
                raise lanes
            for (job, *_), result in zip(items, lanes, strict=True):
                try:
                    if isinstance(result, Exception):
                        raise result
                    if not result.codes.shape[-1]:
                        raise ValueError("no audio generated")
                    if result.finish_reason == "nonfinite":
                        raise FloatingPointError("non-finite logits; refusing to publish audio")
                    with torch.inference_mode():
                        samples = engine.decode_vq_tokens(result.codes).float().cpu().numpy()
                    self.write_wave(job, samples, engine.decoder_model.sample_rate)
                    results[job] = self.success(job)
                except Exception as exc:
                    logger.exception("Speech batch lane {} failed", job)
                    results[job] = self.failure(exc)
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()
        except Exception as exc:
            logger.exception("Speech batch failed")
            for job, *_ in items:
                results.setdefault(job, self.failure(exc))
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        with self.lock:
            for job, *_ in items:
                self.write_result(job, self.batch[job], results[job])
            self.batch.clear()

    @staticmethod
    def reference(job, voice, params):
        if Path(voice).name != voice:
            raise ValueError("invalid voice input path")
        if params.get("voice_description") is not None:
            raise ValueError("voice_description applies only without a reference voice")
        transcript = (params.get("voice_text") or "").strip()
        if not transcript:
            raise ValueError("reference transcript required")
        audio = (JOBS / job / "in" / voice).read_bytes()
        try:
            info = soundfile.info(io.BytesIO(audio))
        except soundfile.LibsndfileError as exc:
            raise ValueError("invalid reference audio") from exc
        if not 0 < info.duration <= MAX_REFERENCE_SECONDS:
            raise ValueError(f"Drama 3 reference must be at most {MAX_REFERENCE_SECONDS} seconds")
        return ServeReferenceAudio(audio=audio, text=transcript, speaker=0)

    @staticmethod
    def no_reference_instruction(params):
        if params.get("voice_text") is not None:
            raise ValueError("voice_text requires a reference voice")
        description = params.get("voice_description")
        if description is None:
            return described_instruction("")
        if not isinstance(description, str):
            raise ValueError("voice_description must be a string")
        description = " ".join(description.split())
        if not 1 <= len(description) <= MAX_DESCRIPTION_CHARS or "<|" in description:
            raise ValueError(f"voice_description must be 1–{MAX_DESCRIPTION_CHARS} characters without <| tokens")
        return described_instruction(description)

    @staticmethod
    def success(job):
        return {"state": "succeeded", "outputs": [f"{job}/out/speech.wav"]}

    @staticmethod
    def failure(exc):
        return {"state": "failed", "error": {"message": str(exc) or type(exc).__name__}}

    @staticmethod
    def write_wave(job, samples, sample_rate):
        output = JOBS / job / "out/speech.wav"
        temporary = output.with_suffix(".part")
        output.parent.mkdir(exist_ok=True)
        soundfile.write(temporary, samples, sample_rate, format="WAV", subtype="PCM_16")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(output)
        Adapter.sync_dir(output.parent)

    @staticmethod
    def sync_dir(directory):
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def write_result(job, stop, result):
        directory = JOBS / job
        if stop == "cancelled":
            (directory / "out/speech.wav").unlink(missing_ok=True)
            result = {"state": "cancelled"}
        elif stop == "paused" and result["state"] == "succeeded":
            result = {"state": "paused"}
        checkpoint = directory / "fish-result.json"
        temp_result = checkpoint.with_suffix(".part")
        with temp_result.open("w") as stream:
            stream.write(json.dumps(result))
            stream.flush()
            os.fsync(stream.fileno())
        temp_result.replace(checkpoint)
        Adapter.sync_dir(directory)

    def synthesise(self, job, request, instruction=None):
        output = JOBS / job / "out/speech.wav"
        result = self.success(job)
        try:
            if not output.exists():
                engine = self.manager.tts_inference_engine
                drama3_prompt.DRAMA3_TTS_INSTRUCTION = instruction or TTS_INSTRUCTION
                try:
                    samples = next(inference_wrapper(request, engine))
                finally:
                    drama3_prompt.DRAMA3_TTS_INSTRUCTION = TTS_INSTRUCTION
                self.write_wave(job, samples, engine.decoder_model.sample_rate)
        except Exception as exc:
            logger.exception("Speech job {} failed", job)
            result = self.failure(exc)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        with self.lock:
            self.write_result(job, self.stop, result)
            self.active = None

    def status(self, job):
        with self.lock:
            if job == self.active or job in self.batch:
                return 200, {"state": "running"}
            checkpoint = JOBS / job / "fish-result.json"
            if checkpoint.is_file():
                return 200, json.loads(checkpoint.read_text())
            return 404, {"error": {"message": "unknown job"}}

    def interrupt(self, job, action):
        with self.lock:
            stop = "cancelled" if action == "cancel" else "paused"
            if job in self.batch:
                if self.batch[job] != "cancelled":
                    self.batch[job] = stop
                return 202, {"state": self.batch[job]}
            if job != self.active:
                return 409, {"error": {"message": "job is not running"}}
            if self.stop != "cancelled":
                self.stop = stop
            return 202, {"state": self.stop}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        job = re.fullmatch(rf"/v1/jobs/({JOB_ID})", self.path)
        if job:
            self.respond(*self.server.adapter.status(job[1]))
        elif self.path == "/health":
            self.respond(200, {"status": "ok"})
        else:
            self.respond(404, {})

    def do_POST(self):
        action = re.fullmatch(rf"/v1/jobs/({JOB_ID})/(pause|cancel)", self.path)
        try:
            if action:
                self.respond(*self.server.adapter.interrupt(action[1], action[2]))
            elif self.path in ("/v1/run", "/v1/run_batch"):
                batch = self.path == "/v1/run_batch"
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= (65536 if batch else 16384):
                    raise ValueError("invalid job request length")
                body = json.loads(self.rfile.read(length))
                start = self.server.adapter.start_batch if batch else self.server.adapter.start
                self.respond(*start(body))
            else:
                self.respond(404, {})
        except (ValueError, KeyError, OSError, TypeError) as exc:
            self.respond(400, {"error": {"message": str(exc)}})

    def log_message(self, format, *args):
        # The model emits synthesis logs. Skip routine job polls and health checks.
        pass


if __name__ == "__main__":
    manager = FishModelManager("tts", "cuda:0", False, False, "/model", None, "modded_dac_vq", reference_sampling="argmax")
    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    server.adapter = Adapter(manager)
    server.serve_forever()
