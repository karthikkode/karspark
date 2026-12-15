"""Small CUDA graph regression before loading the checkpoint."""
from types import SimpleNamespace
import torch
from fish_speech.models.text2semantic.fish_omni.config import AudioDecoderConfig, FishOmniConfig, FishOmniTextConfig
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
from fish_speech.models.text2semantic.fish_omni.batch_decode import generate_batch

torch.set_num_threads(1)
torch.manual_seed(357)
device = torch.device("cuda:0")
dtype = torch.bfloat16
text = FishOmniTextConfig(vocab_size=4100, hidden_size=64, num_hidden_layers=2,
    layer_types=["linear_attention", "full_attention"], num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, rope_theta=1e7, partial_rotary_factor=.25,
    rms_norm_eps=1e-6, max_position_embeddings=32, linear_conv_kernel_dim=4,
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32)
audio = AudioDecoderConfig(dim=64, intermediate_size=128, n_head=4, n_local_heads=2,
    head_dim=16, norm_eps=1e-6, rope_base=1e7, rotary_percent=.25,
    vocab_size=4096, num_codebooks=3, shared_enrichment_layers=1, vq_backbone_codebooks=1)
cfg = FishOmniConfig(text=text, audio_decoder=audio, semantic_start_token_id=4,
    semantic_end_token_id=4099, eos_token_id=0, fp8_experts=False)
with torch.inference_mode():
    torch.cuda.set_per_process_memory_fraction(.02)
    model = FishOmniModel(cfg, FishOmniBackbone(text, fp8_experts=False, dtype=dtype, device=device),
                          FishOmniAudioDecoder(cfg, dtype=dtype, device=device),
                          SimpleNamespace(token_to_id=lambda _: 1)).eval()
    for layer in model.backbone.model.layers:
        for value in layer.mlp.experts.parameters():
            value.normal_(std=.03)
    model.audio_decoder.reference_sampling = "argmax"
    model.decode_slots = 4
    prompts = [torch.full((n,4), 2,dtype=torch.long) for n in (8,31,30,12)]
    results = generate_batch(model,prompts,[11]*4,max_new_tokens=8,temperature=.7,top_k=0,top_p=1.0,epsilon_cutoff=.001)
    for lane,result in enumerate(results):
        assert result.finish_reason in ("length","eos"), (lane,result.finish_reason)
        assert 0 <= result.codes.shape[-1] <= min(8,32-len(prompts[lane]))
    assert results[0].codes.shape[-1] > results[1].codes.shape[-1]
    print([(result.finish_reason, result.codes.shape[-1]) for result in results])
