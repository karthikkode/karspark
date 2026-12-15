"""CPU check of padding-free lane state and attention, without loading weights."""
from types import SimpleNamespace
import torch
from fish_speech.models.text2semantic.fish_omni.config import AudioDecoderConfig, FishOmniConfig, FishOmniTextConfig
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
from fish_speech.models.text2semantic.fish_omni.generate import ensure_drama3_caches, prefill_drama3
from fish_speech.models.text2semantic.fish_omni.prefix_cache import cache_views

torch.set_num_threads(1)
torch.manual_seed(357)
text = FishOmniTextConfig(vocab_size=4100, hidden_size=64, num_hidden_layers=2,
    layer_types=["linear_attention", "full_attention"], num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, rope_theta=1e7, partial_rotary_factor=.25,
    rms_norm_eps=1e-6, max_position_embeddings=256, linear_conv_kernel_dim=4,
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32)
audio = AudioDecoderConfig(dim=64, intermediate_size=128, n_head=4, n_local_heads=2,
    head_dim=16, norm_eps=1e-6, rope_base=1e7, rotary_percent=.25,
    vocab_size=4096, num_codebooks=3, shared_enrichment_layers=1, vq_backbone_codebooks=1)
cfg = FishOmniConfig(text=text, audio_decoder=audio, semantic_start_token_id=4,
    semantic_end_token_id=4099, eos_token_id=0, fp8_experts=False)
with torch.inference_mode():
    model = FishOmniModel(cfg, FishOmniBackbone(text, fp8_experts=False, dtype=torch.float32, device="cpu"),
                          FishOmniAudioDecoder(cfg, dtype=torch.float32, device="cpu"),
                          SimpleNamespace(token_to_id=lambda _: 1)).eval()
    for layer in model.backbone.model.layers:
        for value in layer.mlp.experts.parameters():
            value.normal_(std=.03)
    model.decode_slots = 4
    ensure_drama3_caches(model, 256)
    prompts = []
    # Same reference and different post-prefix lengths, no padding on either.
    for n in (140, 151, 163, 170):
        p = torch.full((n, 4), 2, dtype=torch.long)
        p[[0,131],0] = 1
        p[-1,0] = 3
        prompts.append(p)
    # Tower's batched attention gets the same last state and positions as solo.
    attn = model.audio_decoder.shared_layers[0].transformer_layer.attention
    h = torch.randn((4, 64))
    tokens = torch.tensor([[4,0,3,5],[6,2,7,8],[7,3,8,1],[9,5,6,9]])
    emb = model.audio_decoder.embed_backbone(tokens, model.backbone.embed(tokens[:,0]))
    attn_expected, bb_expected = {}, {}
    for i in reversed(range(4)):
        prompt = prompts[i]
        n = len(prompt)
        prefill_drama3(model, prompt, prompt, torch.arange(n))
        if i:
            for target, source in zip(cache_views(model,n,i),cache_views(model,n),strict=True):
                target.copy_(source)
        attn.static_kv_len = 256
        attn_expected[i] = attn(h[i:i+1], torch.tensor([n-1]))
        attn.static_kv_len = None
        bb_expected[i] = model.backbone(inputs_embeds=emb[i:i+1,None], input_pos=torch.tensor([n]),static_kv_len=256)
    # Undo lane zero's comparison decode without touching other lanes.
    prefill_drama3(model, prompts[0], prompts[0], torch.arange(len(prompts[0])))
    positions = torch.tensor([[len(p)] for p in prompts])
    disabled = 2
    state = model.backbone.model.layers[0].linear_attn
    old_conv, old_recurrent = state.conv_state[disabled].clone(), state.recurrent_state[disabled].clone()
    attn.static_kv_len = 256
    actual_tower = attn(h, positions-1)
    attn.static_kv_len = None
    actual_bb = model.backbone(inputs_embeds=emb[:,None], input_pos=positions, static_kv_len=256,
                               active_rows=torch.arange(4) != disabled)
    for i in range(4):
        torch.testing.assert_close(actual_tower[i:i+1], attn_expected[i], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual_bb[i:i+1], bb_expected[i], atol=1e-5, rtol=1e-5)
    assert torch.equal(old_conv, state.conv_state[disabled])
    assert torch.equal(old_recurrent, state.recurrent_state[disabled])
    print("Uneven prompt lanes match CPU solo attention; stopped-lane recurrence stays frozen.")
