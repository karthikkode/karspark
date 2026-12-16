"""Owner-only, offline SNAC voice adapters. One model per GPU reservation."""
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from snac import SNAC
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from backend import _verify, LoRAProjection
from worker import (require, check, read_manifest, pcm, store, restore, progress, wav, save_json,
                    peak, Paused, JOB_ID, JOBS, learning_rate)

ROOT = Path('/models/audio')
BASE = 128266
PINS = {
    'indic-speak': ('bodhan-ai/indic-speak@76e0814f189321efe550011850cd288dae366aad',
                    '645579dd8b7040a2e53808a10e6b5f6961d1b625a6bee768710fdf507465f53f'),
    'svara-tts-v1': ('kenpath/svara-tts-v1@db8a02fc1e4eab827ff6dda5bed3b56d4d2dd51e',
                     '044e2a10201774018db120391980464472baabf223bd353cea49b17da0b66abc'),
}


def flatten(codes):
    a,b,c = [v.flatten() for v in codes]
    seq = torch.stack([a,b[::2],c[::4],c[1::4],b[1::2],c[2::4],c[3::4]],1)
    return (seq + BASE + 4096*torch.arange(7,device=a.device)).flatten().tolist()


def unpack(ids, device):
    require(len(ids)>0 and len(ids)%7==0,'Incomplete speech frame')
    x = torch.tensor(ids).view(-1,7) - BASE - 4096*torch.arange(7)
    require(x.min()>=0 and x.max()<4096,'Invalid codebook order')
    return [x[:,j].reshape(1,-1).to(device) for j in ([0],[1,4],[2,3,5,6])]


def tokenizer(name):
    path = ROOT/name
    rev, digest = PINS[name]
    require((path/'HF_REVISION').read_text().strip()==rev,'Base revision mismatch')
    _verify(path/'tokenizer.json',digest)
    return Tokenizer.from_file(str(path/'tokenizer.json'))


def prompt(tok,name,text,stock=False):
    enc = lambda t: tok.encode(t,add_special_tokens=False).ids
    speaker = 'Pilot' if not stock else ('Vamsi' if name=='indic-speak' else 'Telugu (Male)')
    if name=='indic-speak':
        return [128259,128000,156938,*enc(speaker),156939,*enc('\n'),*enc(text),128009,128260,128261,128257]
    return [128000,128259,156939,*enc(speaker+': '+text),128260,128009,128261,128257]


def codec(device):
    path = ROOT/'snac-24khz'
    _verify(path/'model.safetensors','973ee1be4032319fd9685ec54eee1b93e79c7bc98c786e67f17c04669714f11d')
    net = SNAC(**json.loads((path/'config.json').read_text()))
    net.load_state_dict(load_file(str(path/'model.safetensors')),strict=True)
    return net.requires_grad_(False).eval().to(device)


def vocoder(device):
    from indic_decoder import VocosDecoder
    path = ROOT/'indic-speak/vocos'
    _verify(path/'decoder.safetensors','fb8f309568812f006a485f2435d2ca8dc8e16a6f9895499a95480107bd82b98b')
    net = VocosDecoder(latent_dim=768,**json.loads((path/'decoder.json').read_text()))
    net.load_state_dict(load_file(str(path/'decoder.safetensors')),strict=True)
    return net.requires_grad_(False).eval().to(device)


class Projection(LoRAProjection):
    def __init__(self, base, rank=32):
        nn.Module.__init__(self)
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.lora_B.weight)
        self.enabled = True
        self.strength = 1.0

    @property
    def weight(self):
        return self.base.weight

    def forward(self,x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + self.strength * F.linear(F.linear(x,self.lora_A.weight.to(x.dtype)),self.lora_B.weight.to(x.dtype))


# rank, passes, peak LR, checkpoint identity. Unit scaling (alpha = rank).
RUNS = {
    None: (32, 4, 1e-4, 'snac-r32-v1'),
    'attention32': (32, 8, 1e-4, 'snac-attention32-v2'),
    'expanded64': (64, 8, 5e-5, 'snac-expanded64-v2'),
}


def attach(lm,rank=32):
    lm.requires_grad_(False)
    layers=[]
    for block in lm.model.layers:
        for key in ('q_proj','k_proj','v_proj','o_proj'):
            layer=Projection(getattr(block.self_attn,key),rank)
            setattr(block.self_attn,key,layer)
            layers.append(layer)
        if rank == 64:
            for key in ('gate_proj', 'up_proj', 'down_proj'):
                layer=Projection(getattr(block.mlp,key),rank)
                setattr(block.mlp,key,layer)
                layers.append(layer)
    return layers


def groups(samples):
    batch=[]
    for i in sorted(range(len(samples)),key=lambda j:len(samples[j][0])):
        if batch and (len(batch)>=12 or (len(batch)+1)*len(samples[i][0])>4096):
            yield batch
            batch=[]
        batch.append(i)
    if batch:
        yield batch


def objective(lm,batch,device):
    ids=nn.utils.rnn.pad_sequence([r[0] for r in batch],batch_first=True,padding_value=128263).to(device)
    labels=nn.utils.rnn.pad_sequence([r[1] for r in batch],batch_first=True,padding_value=-100).to(device)
    # Right padding follows every supervised token. Causal attention never sees future pads.
    h=lm.model(input_ids=ids[:,:-1],use_cache=False).last_hidden_state
    y=labels[:,1:]
    mask=y!=-100
    return F.cross_entropy(lm.lm_head(h[mask]).float(),y[mask])


@torch.inference_mode()
def generate(lm,codec_net,dec,prefix,seed,device):
    torch.manual_seed(seed)
    x=torch.tensor([prefix],device=device)
    out=lm.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=1050,
                    do_sample=True,temperature=.6,top_p=.9,top_k=50,
                    eos_token_id=[128258,128009,128001],pad_token_id=128263)
    ids=out[0,len(prefix):].tolist()
    audio=[]
    for t in ids:
        if not BASE<=t<BASE+7*4096:
            break
        audio.append(t)
    frames=[audio[i:i+7] for i in range(0,len(audio)-6,7)]
    good=[f for f in frames if all(0<=t-BASE-4096*k<4096 for k,t in enumerate(f))]
    if not good:
        return None
    codes=unpack(sum(good,[]),device)
    return dec(codec_net.quantizer.from_codes(codes))[0,0].cpu().float()



# Profiles share the same prompt and per-line seed. Only the sampler changes.
PROFILES = {
    'original': (.60, .90, 1., False),
    'guarded': (.60, .90, 1., True),
    'precise': (.43, .82, 1.04, True),
    'fluid': (.76, .95, 1.06, True),
}


class CodebookMask:
    def __init__(self, start):
        self.start = start

    def __call__(self, input_ids, scores):
        n = input_ids.shape[1] - self.start
        lo = BASE + n % 7 * 4096
        result = torch.full_like(scores, -torch.inf)
        result[:, lo:lo+4096] = scores[:, lo:lo+4096]
        if n >= 7 and n % 7 == 0:
            result[:, 128258] = scores[:, 128258]
        return result


@torch.no_grad()
def audition(job, plan, targets, digest, seed, net, dec, tok, name):
    rank,passes,_,version=RUNS[plan.get('experiment')]
    require(plan['epoch'] <= passes, 'Epoch outside experiment')
    profiles = plan.get('profiles', ['original'])
    require(isinstance(profiles, list) and 1 <= len(profiles) <= len(PROFILES)
            and all(isinstance(k,str) and k in PROFILES for k in profiles)
            and len(set(profiles)) == len(profiles) and len(targets)*len(profiles) <= 100,
            'Invalid sampler selection')
    folder = Path('/speech-adapters') / plan['adapter_job']
    lm = LlamaForCausalLM.from_pretrained(str(ROOT/name), local_files_only=True, dtype=torch.bfloat16,
                                          attn_implementation='sdpa', use_safetensors=True)
    layers = attach(lm,rank)
    strength = float(plan.get('strength', 1.0))
    for layer in layers:
        layer.strength = strength
    lm.eval().to('cuda')
    params = {k:v for k,v in lm.named_parameters() if v.requires_grad}
    require(len(params)==(224 if rank==32 else 392), 'Wrong projection layout')
    identity = dict(model=name+'-lora', base=PINS[name][0], seed=seed, format=version,
                    adapter_job=plan['adapter_job'], epoch=plan['epoch'])
    state = restore(folder / f"e{plan['epoch']:02d}.safetensors", params, identity)
    outputs, stats = [], []
    total = len(targets)*len(profiles)
    cache = job/'ckpt'
    cache.mkdir(exist_ok=True)
    for i,r in enumerate(targets):
        prefix = prompt(tok,name,r['text'])
        x = torch.tensor([prefix],device='cuda')
        for key in profiles:
            check(job)
            progress(job,'reading-'+key,len(stats),total)
            base = key+'-'+r['id']
            receipt = cache/(base+'.json')
            if not receipt.exists():
                temp, top, penalty, guarded = PROFILES[key]
                torch.manual_seed(seed+i)
                out = lm.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=1050,
                                  do_sample=True,temperature=temp,top_p=top,top_k=50,
                                  repetition_penalty=penalty, eos_token_id=[128258,128009,128001],
                                  logits_processor=[CodebookMask(len(prefix))] if guarded else [],
                                  pad_token_id=128263)
                ids = out[0,len(prefix):].tolist()
                audio = []
                for t in ids:
                    if not BASE <= t < BASE+7*4096:
                        break
                    audio.append(t)
                frames = [audio[k:k+7] for k in range(0,len(audio)-6,7)]
                good = [f for f in frames if all(0<=t-BASE-4096*j<4096 for j,t in enumerate(f))]
                files = []
                if good:
                    z = net.quantizer.from_codes(unpack(sum(good,[]),'cuda'))
                    for label,decoder in [('vocos',dec),('snac',net.decoder)]:
                        if decoder is None:
                            continue
                        fname = base+'-'+label+'.wav'
                        torch.manual_seed(seed+i)
                        wav(job/'out'/fname,decoder(z)[0,0].float().cpu())
                        files.append(fname)
                save_json(receipt,dict(id=r['id'],profile=key,frames=len(good),dropped=len(frames)-len(good),
                                       partial=len(audio)%7,ended=ids[-1]==128258,files=files))
            row = json.loads(receipt.read_bytes())
            stats.append(row)
            outputs.extend(row['files'])
    save_json(job/'out/report.json',dict(identity,step=state['step'],manifest_sha256=digest,
              profiles=PROFILES,strength=strength,readings=stats,peak_gib=peak()))
    progress(job,'complete',total,total)
    return dict(state='succeeded',outputs=[f'{job.name}/out/{o}' for o in ['report.json',*outputs]])

def run(spec):
    job=Path(spec['job_dir'])
    model=spec['model']
    name=model.removesuffix('-lora')
    require(name in PINS and JOB_ID.fullmatch(job.name),'Unknown adapter')
    plan,targets,digest=read_manifest(spec,job)
    if plan['action']=='audition':
        require(name in PINS,'Unknown checkpoint')
        check(job)
        pcm(spec['clips'][0],job,plan['clips'][0])
        return audition(job,plan,targets,digest,spec['seed'],codec('cuda'),vocoder('cuda') if name=='indic-speak' else None,tokenizer(name),name)
    rank,passes,peak_lr,version=RUNS[plan.get('experiment')]
    seed=spec['seed']
    folder=Path('/speech-adapters')/job.name
    require(not folder.is_symlink(),'Bad folder')
    folder.mkdir(mode=0o700,exist_ok=True)
    identity=dict(base=PINS[name][0],model=model,seed=seed,manifest_sha256=digest,adapter_job=job.name,format=version)
    device='cuda'
    torch.manual_seed(seed)
    tok=tokenizer(name)
    net=codec(device)
    dec=vocoder(device) if name=='indic-speak' else net.decoder
    rows=plan['clips']
    samples=[]
    outputs=[]
    cache=job/'ckpt'
    cache.mkdir(exist_ok=True)
    for i,(path,row) in enumerate(zip(spec['clips'],rows,strict=True)):
        check(job)
        if i%50==0:
            progress(job,'encoding',i,len(rows))
        data=pcm(path,job,row)
        file=cache/(row['sha256']+'.json')
        if file.exists():
            audio=json.loads(file.read_bytes())
            unpack(audio,'cpu')
        else:
            with torch.no_grad():
                audio=flatten(net.encode(data[None,None].to(device)))
            save_json(file,audio)
        if i==plan['reference']:
            codes=unpack(audio,device)
            for key,decoder in [('stock',net.decoder),('model',dec)]:
                fname='roundtrip-'+key+'.wav'
                wav(job/'out'/fname,decoder(net.quantizer.from_codes(codes))[0,0,:len(data)].cpu())
                outputs.append(fname)
        prefix=prompt(tok,name,row['text'])
        target=audio+[128258]
        samples.append((torch.tensor(prefix+target),torch.tensor([-100]*len(prefix)+target)))
    check(job)
    progress(job,'loading',0,1)
    lm=LlamaForCausalLM.from_pretrained(str(ROOT/name),local_files_only=True,dtype=torch.bfloat16,
                                        attn_implementation='sdpa',use_safetensors=True)
    layers=attach(lm,rank)
    lm.to(device)
    params={k:v for k,v in lm.named_parameters() if v.requires_grad}
    require(len(params)==(224 if rank==32 else 392) and all('lora_' in k for k in params),'Bad projection layout')
    opt=torch.optim.AdamW(params.values(),lr=peak_lr,foreach=True)
    batches=list(groups(samples))
    total=len(batches)*passes
    latest=folder/'resume.safetensors'
    state=dict(identity,step=0,training_s=0.,loss_sum=0.,epochs=[])
    if latest.exists():
        state=restore(latest,params,identity,opt)

    def read(label):
        lm.eval()
        for layer in layers:
            layer.enabled=label!='base'
        for i,r in enumerate(targets):
            check(job)
            fname=label+'-'+r['id']+'.wav'
            path=job/'out'/fname
            if not path.exists():
                progress(job,'reading-'+label,i,len(targets))
                y=generate(lm,net,dec,prompt(tok,name,r['text'],label=='base'),seed+i,device)
                if y is None:
                    continue
                wav(path,y)
            outputs.append(fname)
        for layer in layers:
            layer.enabled=True
        lm.train()

    read('base')
    for epoch in range(1,passes+1):
        order=batches.copy()
        random.Random(seed+epoch).shuffle(order)
        for j,idx in enumerate(order):
            step=(epoch-1)*len(order)+j+1
            if step<=state['step']:
                continue
            if (job/'PAUSE').exists():
                if state['step']:
                    store(latest,params,state,opt)
                raise Paused()
            start=time.monotonic()
            torch.manual_seed(seed+step)
            opt.param_groups[0]['lr']=learning_rate(step,total)*(peak_lr/1e-4)
            opt.zero_grad(set_to_none=True)
            loss=objective(lm,[samples[i] for i in idx],device)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            require(torch.isfinite(loss) and (step>1 or norm.item()>0),'Bad gradient')
            opt.step()
            torch.cuda.synchronize()
            state['step']=step
            state['training_s']+=time.monotonic()-start
            state['loss_sum']+=loss.item()
            if j==len(order)-1:
                state['epochs'].append(dict(epoch=epoch,step=step,loss=state['loss_sum']/len(order)))
                state['loss_sum']=0.
                store(folder/f'e{epoch:02d}.safetensors',params,dict(identity,epoch=epoch,step=step))
            if step%50==0 or j==len(order)-1:
                store(latest,params,state,opt)
            progress(job,'training',step,total,epoch=epoch,loss=loss.item(),
                     seconds_per_step=state['training_s']/step,peak_gib=peak())
        if epoch in ((1,2,4) if passes==4 else (2,4,6,8)):
            label=f'e{epoch:02d}'
            if state['step']==epoch*len(order):
                restore(folder/(label+'.safetensors'),params,dict(identity,epoch=epoch))
                read(label)
            else:
                outputs.extend(f"{label}-{r['id']}.wav" for r in targets
                               if (job/'out'/f"{label}-{r['id']}.wav").is_file())
    save_json(job/'out/report.json',dict(state,rank=rank,peak_lr=peak_lr,steps=total,clips=len(rows),outputs=outputs,
              trainable=sum(p.numel() for p in params.values()),peak_gib=peak()))
    progress(job,'complete',total,total)
    return dict(state='succeeded',outputs=[f'{job.name}/out/{o}' for o in ['report.json',*outputs]])
