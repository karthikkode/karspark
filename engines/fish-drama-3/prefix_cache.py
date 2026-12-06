"""A single prefill checkpoint for the serialized Fish model worker."""

from dataclasses import dataclass

import torch


def prefix_checkpoint(model, prompt, chunk_size):
    """End on the original chunk grid and leave the tower's next label in the key."""
    message_start = model.tokenizer.token_to_id("<|im_start|>")
    boundaries = torch.where(prompt[:, 0] == message_start)[0]
    if len(boundaries) < 2:
        return 0
    return (int(boundaries[1]) - 1) // chunk_size * chunk_size


def cache_views(model, count):
    for layer in model.backbone.model.layers:
        if layer.layer_type == "full_attention":
            yield layer.self_attn.k_cache[:, :, :count]
            yield layer.self_attn.v_cache[:, :, :count]
        else:
            yield layer.linear_attn.conv_state
            yield layer.linear_attn.recurrent_state
    tower = model.audio_decoder
    for layer in (*tower.shared_layers, *tower.residual_layers):
        attention = layer.transformer_layer.attention
        yield attention.k_cache[:, :, :count]
        yield attention.v_cache[:, :, :count]


@dataclass
class PrefixSnapshot:
    rows: torch.Tensor
    buffers: tuple[torch.Tensor, ...]

    @classmethod
    def capture(cls, model, rows, count):
        return cls(rows[: count + 1].clone(),
                   tuple(view.clone() for view in cache_views(model, count)))

    def restore(self, model, rows, count):
        if not torch.equal(rows[: count + 1], self.rows):
            return False
        for view, saved in zip(cache_views(model, count), self.buffers, strict=True):
            view.copy_(saved)
        return True
