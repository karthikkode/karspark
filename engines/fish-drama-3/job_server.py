"""Loopback job adapter for one short Drama 3 narration chunk per core job."""

import gc
import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from threading import Lock, Thread

import soundfile
import torch
from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.text2semantic.fish_omni import generate as drama3_prompt
from fish_speech.models.text2semantic.inference import decode_to_audio, load_codec_model
from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest
from loguru import logger
from tools.server.inference import inference_wrapper
from tools.server.model_manager import ModelManager


JOBS = Path("/jobs")
JOB_ID = r"job_[0-9a-f]{16}"
MAX_REFERENCE_SECONDS = 180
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

    def encode_reference(self, reference_audio, enable_reference_audio):
        if not self.fp32_encoder:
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


class FishModelManager(ModelManager):
    def warm_up(self, engine):
        # Keep the original codec for reference encoding and load a separate
        # FP32 copy for waveform generation so the voice prompt stays identical.
        waveform_codec = load_codec_model("/model/codec.pth", self.device, torch.float32)
        self.tts_inference_engine = Float32WaveformEngine(engine, waveform_codec)
        super().warm_up(self.tts_inference_engine)


class Adapter:
    def __init__(self, manager):
        self.manager = manager
        self.lock = Lock()
        self.active = None
        self.stop = None

    def start(self, body):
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
            # The cache is keyed by reference audio, not by encoder precision.
            use_memory_cache="off",  # bound resident memory across projects and reference recordings
            **sampling,
        )
        with self.lock:
            if self.active is not None:
                return 409, {"error": {"message": "a speech job is already running"}}
            self.active, self.stop = job, None
            self.manager.tts_inference_engine.fp32_encoder = bool(params.get("fp32_encoder"))
            Thread(target=self.synthesise, args=(job, request, instruction), daemon=True).start()
        return 202, {"job_id": job}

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

    def synthesise(self, job, request, instruction=None):
        directory = JOBS / job
        output = directory / "out" / "speech.wav"
        temporary = output.with_suffix(".part")
        checkpoint = directory / "fish-result.json"
        result = {"state": "succeeded", "outputs": [f"{job}/out/speech.wav"]}
        try:
            if not output.exists():
                engine = self.manager.tts_inference_engine
                # One job runs at a time, so the module-level system instruction is this job's alone.
                drama3_prompt.DRAMA3_TTS_INSTRUCTION = instruction or TTS_INSTRUCTION
                try:
                    samples = next(inference_wrapper(request, engine))
                finally:
                    drama3_prompt.DRAMA3_TTS_INSTRUCTION = TTS_INSTRUCTION
                output.parent.mkdir(exist_ok=True)
                soundfile.write(
                    temporary, samples, engine.decoder_model.sample_rate,
                    format="WAV", subtype="PCM_16",
                )
                with temporary.open("rb") as stream:
                    os.fsync(stream.fileno())
                temporary.replace(output)
                fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except Exception as exc:
            logger.exception("Speech job {} failed", job)
            result = {"state": "failed", "error": {"message": str(exc) or type(exc).__name__}}
        finally:
            # Return transient encoder/decoder allocations before core releases the GPU slot.
            # A prior long reference otherwise leaves ~11 GiB reserved across later Comfy work.
            gc.collect()
            torch.cuda.empty_cache()
        with self.lock:
            if self.stop == "cancelled":
                output.unlink(missing_ok=True)
                result = {"state": "cancelled"}
            elif self.stop == "paused" and result["state"] == "succeeded":
                result = {"state": "paused"}
            temp_result = checkpoint.with_suffix(".part")
            with temp_result.open("w") as stream:
                stream.write(json.dumps(result))
                stream.flush()
                os.fsync(stream.fileno())
            temp_result.replace(checkpoint)
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            self.active = None

    def status(self, job):
        with self.lock:
            if job == self.active:
                return 200, {"state": "running"}
            checkpoint = JOBS / job / "fish-result.json"
            if checkpoint.is_file():
                return 200, json.loads(checkpoint.read_text())
            return 404, {"error": {"message": "unknown job"}}

    def interrupt(self, job, action):
        with self.lock:
            if job != self.active:
                return 409, {"error": {"message": "job is not running"}}
            if self.stop != "cancelled":
                self.stop = "cancelled" if action == "cancel" else "paused"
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
            elif self.path == "/v1/run":
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("invalid job request length")
                body = json.loads(self.rfile.read(length))
                self.respond(*self.server.adapter.start(body))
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
