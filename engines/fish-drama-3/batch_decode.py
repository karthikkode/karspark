"""Single-GPU CUDA-graph decode for independent, unpadded Drama 3 prompts."""

import os
import time
from dataclasses import dataclass

import torch
from loguru import logger

from fish_speech.models.text2semantic.fish_omni.generate import (
    Drama3DecodeGraphs,
    ensure_drama3_caches,
    prefill_drama3,
    resolve_epsilon_cutoff,
)
from fish_speech.models.text2semantic.fish_omni.prefix_cache import cache_views
from fish_speech.models.text2semantic.fish_omni.tower import RAS_WINDOW_FRAMES


@dataclass
class LaneResult:
    codes: torch.Tensor
    finish_reason: str
    decode_s: float


class BatchDecodeGraphs(Drama3DecodeGraphs):
    def __init__(self, model, batch_size):
        super().__init__(model)
        device = model.device
        self.hidden = self.hidden.repeat(batch_size, 1)
        self.next_hidden = torch.empty_like(self.hidden)
        self.position = self.position.repeat(batch_size, 1)
        self.frame = self.frame.repeat(batch_size, 1)
        self.sampled = torch.empty_like(self.frame)
        self.history = self.history.repeat(batch_size, 1)
        self.finite = self.finite.repeat(batch_size)
        self.active = torch.ones_like(self.finite)
        self.remaining = torch.ones(batch_size, dtype=torch.long, device=device)
        self.generators = tuple(torch.Generator(device=device) for _ in range(batch_size))

    @classmethod
    def for_batch(cls, model, size):
        if not 2 <= size <= model.decode_slots:
            raise ValueError("batch size exceeds available Drama 3 lanes")
        devices = {p.device for p in model.backbone.parameters()} | {model.device}
        if len(devices) != 1 or model.device.type != "cuda" or os.getenv("FISH_DRAMA3_CUDA_GRAPH") == "0":
            raise ValueError("batched decode requires CUDA graphs on a single device")
        if model.audio_decoder.reference_sampling is None:
            raise ValueError("batched decode requires reference sampling")
        capacity = cls.graph_capacity(model)
        ensure_drama3_caches(model, capacity)
        graphs = model.batch_graphs.get(size)
        if graphs is None or graphs.reference_sampling != model.audio_decoder.reference_sampling:
            graphs = cls(model, size)
            start = time.perf_counter()
            with torch.cuda.device(model.device):
                for kv_len in graphs.buckets:
                    graphs.capture(kv_len)
            logger.info("Drama 3 batch {} graphs captured in {:.2f}s", size, time.perf_counter()-start)
            model.batch_graphs[size] = graphs
        return graphs

    def new_graph(self):
        graph = torch.cuda.CUDAGraph()
        for generator in self.generators:
            graph.register_generator_state(generator)
        return graph

    def run(self, kv_len):
        backbone, tower = self.model.backbone, self.model.audio_decoder
        logits = backbone.compute_logits(self.hidden)
        self.finite.copy_(torch.isfinite(logits).all(-1))
        sampled = tower.decode_step(
            logits, self.hidden, self.position, self.frame, self.history,
            temperature=self.temperature, top_k=self.top_k, top_p=self.top_p,
            epsilon_cutoff=self.epsilon_cutoff, check_finite=False, generators=self.generators,
        )
        self.sampled.copy_(sampled)
        self.remaining.sub_(self.active.to(self.remaining.dtype))
        self.active.logical_and_(
            self.finite & (sampled[:, 0] != self.model.config.eos_token_id) & (self.remaining > 0)
        )
        # Finished lanes remain in the fixed-width graph but their linear attention
        # and convolution freeze. Their unused KV writes never affect another lane.
        frame = torch.where(self.active[:, None], sampled, self.frame)
        embeddings = tower.embed_backbone(frame, backbone.embed(frame[:, 0]))
        hidden = backbone(inputs_embeds=embeddings[:, None], input_pos=self.position + 1,
                          static_kv_len=kv_len, active_rows=self.active)
        self.next_hidden.copy_(hidden[:, 0])

    def load_prompt(self, lane, hidden, frames, seed):
        self.generators[lane].manual_seed(min(abs(seed), 1 << 31))
        self.hidden[lane].copy_(hidden[-1])
        self.position[lane].fill_(len(frames) - 1)
        self.frame[lane].copy_(frames[-1])
        window = frames[-RAS_WINDOW_FRAMES:, 0]
        self.history[lane].fill_(-1)
        self.history[lane, -len(window):].copy_(window)

    def step(self, largest_position, output):
        kv_len = next(b for b in self.buckets if b >= largest_position + 2)
        self.graphs[kv_len].replay()
        output.copy_(self.sampled[:, 1:])
        status = torch.stack((self.sampled[:, 0], self.finite.long()), dim=1)
        active = self.active[:, None]
        self.hidden.copy_(torch.where(active, self.next_hidden, self.hidden))
        self.frame.copy_(torch.where(active, self.sampled, self.frame))
        history = torch.cat((self.history[:, 1:], self.sampled[:, :1]), dim=1)
        self.history.copy_(torch.where(active, history, self.history))
        self.position.add_(active.to(self.position.dtype))
        return status.tolist()


@torch.inference_mode()
def generate_batch(model, prompts, seeds, *, max_new_tokens, temperature, top_k, top_p, epsilon_cutoff):
    """Returns one output per prompt, terminating each lane independently."""
    if len(prompts) != len(seeds):
        raise ValueError("one seed required for each prompt")
    lengths = [len(prompt) for prompt in prompts]
    capacity = Drama3DecodeGraphs.graph_capacity(model)
    budgets = [min(max_new_tokens, capacity - length) for length in lengths]
    if min(budgets) <= 0:
        raise ValueError("each prompt needs room for at least one generated frame")
    graphs = BatchDecodeGraphs.for_batch(model, len(prompts))
    # Prefill with exact r17 kernels and no padding. Save the state to its
    # final lane, using lane zero as scratch, and prefill lane zero last.
    for lane in reversed(range(len(prompts))):
        prompt = prompts[lane]
        frames = prompt.to(model.device)
        positions = torch.arange(len(prompt), device=model.device)
        hidden = prefill_drama3(model, prompt, frames, positions)
        graphs.load_prompt(lane, hidden, frames, seeds[lane])
        if lane:
            for dst, src in zip(cache_views(model, len(prompt), lane),
                                cache_views(model, len(prompt)), strict=True):
                dst.copy_(src)

    graphs.temperature.fill_(temperature)
    graphs.top_k.fill_(top_k)
    graphs.top_p.fill_(top_p)
    graphs.epsilon_cutoff.fill_(resolve_epsilon_cutoff(graphs.reference_sampling, epsilon_cutoff))
    graphs.active.fill_(True)
    graphs.remaining.copy_(torch.tensor(budgets, device=model.device))
    budget = max(budgets)
    output = torch.empty((len(prompts), budget, prompts[0].shape[1] - 1),
                         dtype=torch.long, device=model.device)
    finished = {}
    # Track position after each live frame. Finished rows still use a single
    # scratch write at position+1; its extent was already safe in their last step.
    positions = [length - 1 for length in lengths]
    torch.cuda.synchronize(model.device)
    started = time.perf_counter()
    for step in range(budget):
        statuses = graphs.step(max(positions), output[:, step])
        elapsed = time.perf_counter() - started
        for lane, (token, finite) in enumerate(statuses):
            if lane in finished:
                continue
            if not finite:
                finished[lane] = (step, "nonfinite", elapsed)
            elif token == model.config.eos_token_id:
                finished[lane] = (step, "eos", elapsed)
            else:
                if step + 1 == budgets[lane]:
                    finished[lane] = (step + 1, "length", elapsed)
                else:
                    positions[lane] += 1
        if len(finished) == len(prompts):
            break
    output = output.cpu()
    return [LaneResult(output[lane, :n].T.contiguous(), reason, seconds)
            for lane, (n, reason, seconds) in sorted(finished.items())]
