"""CPU verification of both token formats, the two decoders and masked LoRA gradients."""
import torch
from transformers import LlamaConfig
import discrete as d

net=d.codec('cpu')
dec=d.vocoder('cpu')
codes=net.encode(torch.randn(1,1,24000)*.03)
audio=d.flatten(codes)
assert all(torch.equal(a,b) for a,b in zip(codes,d.unpack(audio,'cpu'),strict=True))
for decoder in [net.decoder,dec]:
    assert torch.isfinite(decoder(net.quantizer.from_codes(codes))).all()
for name in d.PINS:
    tok=d.tokenizer(name)
    ids=d.prompt(tok,name,'తెలుగు')
    assert ids[-2:]==[128261,128257]
    assert tok.id_to_token(128257) in ('<custom_token_1>','<|start_of_speech|>')
    assert tok.id_to_token(128266) in ('<custom_token_10>','<|snac_0|>')
    assert d.prompt(tok,name,'తెలుగు',True)!=ids
    cfg=LlamaConfig.from_pretrained(str(d.ROOT/name),local_files_only=True)
    assert cfg.num_hidden_layers==28
lm=d.LlamaForCausalLM(LlamaConfig(vocab_size=156960,hidden_size=64,intermediate_size=128,
    num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=1)).to(torch.bfloat16)
d.attach(lm)
batch=[(torch.tensor(ids+audio[:14]),torch.tensor([-100]*len(ids)+audio[:14]))]
loss=d.objective(lm,batch,'cpu')
loss.backward()
assert torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().max()>0 for p in lm.parameters())
print("Verified SNAC, decoder, both prompts and masked adapter gradients.")

mask = d.CodebookMask(3)
for n in range(15):
    scores = mask(torch.ones((1,n+3),dtype=torch.long),torch.zeros((1,156960)))
    ok = torch.isfinite(scores[0])
    start = d.BASE + n%7*4096
    assert ok[start:start+4096].all()
    assert ok[128258].item() == (n in (7,14))
    assert ok.sum().item()==4096+int(n in (7,14))

for key in ('attention32','expanded64'):
    rank,passes,lr,_=d.RUNS[key]
    assert passes==8 and lr==(1e-4 if rank==32 else 5e-5)
    model=d.LlamaForCausalLM(lm.config).to(torch.bfloat16)
    layers=d.attach(model,rank)
    assert len(layers)==(4 if rank==32 else 7)
    d.objective(model,batch,'cpu').backward()
    for layer in layers:
        assert layer.lora_A.weight.shape[0]==rank
        assert layer.base.weight.grad is None
        assert layer.lora_B.weight.grad.abs().max()>0

projection=d.Projection(torch.nn.Linear(8,12),64)
x=torch.randn(4,8)
with torch.no_grad():
    projection.lora_B.weight.normal_()
    base=projection.base(x)
    delta=projection(x)-base
    assert delta.abs().max()>0
    for scale in [0.,.5,.75,.85,1.,1.15]:
        projection.strength=scale
        torch.testing.assert_close(projection(x),base+scale*delta)
