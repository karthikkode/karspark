"""The pinned IndicF5 CFM and Vocos, with only rank-32 DiT projections trainable.

No Hub lookup, model.py, dynamic checkpoint code or pretrained loader runs here.
The four model source files are verified at image build time.
"""
import hashlib
from pathlib import Path

import torch
import torchaudio
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import load_file
from vocos import Vocos

from f5_tts.model.backbones.dit import DiT
from f5_tts.model.cfm import CFM
from f5_tts.model.utils import get_tokenizer


BASE = Path("/models/audio/indicf5")
VOCOS = Path("/models/audio/vocos-mel-24khz/config.yaml")
REVISION = "ai4bharat/IndicF5@fb652a96e508091045890dae5bb99fe511facbcf"
WEIGHTS_SHA = "ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c"
VOCAB_SHA = "d3a5ff6aac12ea4fb50628a66a97b20c1e83b9e5ca356e5afae17b511cda96df"
VOCOS_SHA = "da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc"
RANK = ALPHA = 32
TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.ff.0.0", "ff.ff.2")
HOP = 256


def _verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def _load():
    weights, vocab = BASE / "model.safetensors", BASE / "checkpoints/vocab.txt"
    if (BASE / "HF_REVISION").read_text().strip() != REVISION:
        raise ValueError("Unexpected IndicF5 revision")
    _verify(weights, WEIGHTS_SHA)
    _verify(vocab, VOCAB_SHA)
    # Vocos.from_hparams selects Python classes from the YAML. Only use the audited configuration.
    _verify(VOCOS, VOCOS_SHA)
    tokens, count = get_tokenizer(str(vocab), "custom")
    if count != 2545 or tokens.get(" ") != 0:
        raise ValueError("Unexpected IndicF5 tokenizer")
    transformer = DiT(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4,
                      mel_dim=100, text_num_embeds=count)
    model = CFM(transformer=transformer, vocab_char_map=tokens, odeint_kwargs={"method": "euler"})
    vocoder = Vocos.from_hparams(str(VOCOS))
    state = load_file(str(weights), device="cpu")
    for prefix, module in (("ema_model._orig_mod.", model), ("vocoder._orig_mod.", vocoder)):
        params = {k.removeprefix(prefix): state.pop(k) for k in list(state) if k.startswith(prefix)}
        module.load_state_dict(params, strict=True)
        module.eval().requires_grad_(False)
        del params
    if state:
        raise ValueError("Unexpected tensors outside the acoustic model and Vocos")
    return model, vocoder


class LoRAProjection(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Linear(base.in_features, RANK, bias=False)
        self.lora_B = nn.Linear(RANK, base.out_features, bias=False)
        nn.init.zeros_(self.lora_B.weight)
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + self.lora_B(self.lora_A(x)) * (ALPHA / RANK)


def _inject(model):
    projections = []
    for block in model.transformer.transformer_blocks:
        for path in TARGETS:
            linear = block.get_submodule(path)
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"Expected a linear projection at {path}")
            projection = LoRAProjection(linear)
            block.set_submodule(path, projection)
            projections.append(projection)
    return projections


class Backend:
    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            raise RuntimeError("IndicF5 training requires the Spark CUDA BF16 runtime")
        self.model, self.vocoder = _load()
        self.projections = _inject(self.model)
        self.model.to(self.device)
        self.vocoder.to(self.device)
        params = self.adapters()
        if (len(self.projections) != 132 or len(params) != 264 or
                sum(p.numel() for p in params.values()) != 10_092_544 or
                any(p.dtype != torch.float32 for p in params.values())):
            raise ValueError("Unexpected IndicF5 rank-32 trainable parameters")
        # Cache the same CPU transform used by the pinned CustomDataset, one per process.
        self._mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=24000, n_fft=1024, win_length=1024, hop_length=HOP, n_mels=100,
            power=1, center=True, normalized=False, norm=None,
        )

    def adapters(self):
        return {name: p for name, p in self.model.named_parameters() if p.requires_grad}

    def set_enabled(self, enabled):
        for projection in self.projections:
            projection.enabled = enabled

    def check_text(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected a nonempty transcript")
        # Upstream silently maps unknown characters to the space token.
        if any(c not in self.model.vocab_char_map for c in text):
            raise ValueError("Unsupported character in IndicF5 input")

    @torch.no_grad()
    def mel(self, pcm):
        if pcm.ndim != 1 or pcm.device.type != "cpu" or pcm.dtype != torch.float32:
            raise ValueError("Expected a mono float32 CPU waveform at 24 kHz")
        mel = self._mel(pcm.unsqueeze(0)).clamp_min_(1e-5).log_()
        return mel[0].transpose(0, 1).contiguous()

    def loss(self, mels, texts):
        if not mels or len(mels) != len(texts) or not all(p.enabled for p in self.projections):
            raise ValueError("Training requires enabled adapters and a nonempty paired batch")
        for m, text in zip(mels, texts):
            self.check_text(text)
            if m.ndim != 2 or m.size(1) != 100 or not len(text) <= len(m) <= 4096:
                raise ValueError("Invalid mel shape or transcript would be truncated")
        # The upstream random span has width max(lens). Padding to any other width breaks its mask.
        lengths = torch.tensor([len(m) for m in mels], device=self.device)
        batch = pad_sequence(mels, batch_first=True).to(self.device)
        self.model.train()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            loss, _, _ = self.model(batch, list(texts), lens=lengths)
        return loss

    @torch.inference_mode()
    def synthesize(self, pcm, ref_text, text, seed):
        self.check_text(ref_text)
        self.check_text(text)
        ref = ref_text.rstrip()
        ref += " " if ref.endswith(".") else ". "
        self.check_text(ref)
        rms = pcm.square().mean().sqrt().item()
        if not 0 < rms <= 1:
            raise ValueError("Invalid reference level")
        gain = max(1.0, 0.1 / rms)
        cond = self.mel(pcm * gain).unsqueeze(0).to(self.device)
        # Match IndicF5's UTF-8 timing heuristic. Never consult a target audio duration.
        context = cond.size(1)
        duration = context + int((pcm.numel() // HOP) * len(text.encode()) / len(ref.encode()))
        if len(ref + text) > context or not context + 2 <= duration <= 4096:
            raise ValueError("Use a longer reference or a shorter target")
        # CFM.sample sets eval and calls manual_seed. Auditions must not alter the training RNG.
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                generated, _ = self.model.sample(
                    cond=cond, text=[ref + text], duration=duration, steps=32,
                    cfg_strength=2.0, sway_sampling_coef=-1, seed=seed,
                )
            features = generated[:, context:, :].float().transpose(1, 2)
            pcm_out = self.vocoder.decode(features)[0].float().cpu() / gain
        if pcm_out.ndim != 1 or not torch.isfinite(pcm_out).all():
            raise RuntimeError("Invalid IndicF5 audio")
        return pcm_out
