import argparse, json, random, time, math
from pathlib import Path
import torch
import torch.nn.functional as F
from experiment import MiniGPT

def geometry(x):
    x=x.detach().float()
    x=x-x.mean(0)
    s=torch.linalg.svdvals(x)
    p=s.square()/s.square().sum().clamp_min(1e-12)
    return float(torch.exp(-(p*p.clamp_min(1e-12).log()).sum()))

def alignment(x, inv):
    x=F.normalize(x.detach().float()-x.detach().float().mean(0),dim=-1)
    d=x@x.T
    z=torch.tensor([inv[i] for i in range(16)]).float()
    mask=torch.triu(torch.ones(16,16,dtype=torch.bool),1)
    y=d[mask]
    return [float(torch.corrcoef(torch.stack([y,torch.cos(2*math.pi*k*(z[:,None]-z[None,:])/16)[mask]]))[0,1]) for k in range(1,9)]

def run(a, ds, ws, mode):
    rng=random.Random(ds)
    p=list(range(16)); rng.shuffle(p)
    inv={v:i for i,v in enumerate(p)}
    # Hold out unordered pairs, preventing reverse-pair leakage.
    pairs=[(i,j) for i in range(16) for j in range(i,16)]
    rng.shuffle(pairs)
    def expand(ps):
        return [(i,j) for i,j in ps]+[(j,i) for i,j in ps if i!=j]
    def encode(ps,noise=False):
        return torch.tensor([[16,i,j,17,rng.randrange(16) if noise else p[(inv[i]+inv[j])%16]] for i,j in ps])
    train=encode(expand(pairs[:102]),mode=='random')
    test=encode(expand(pairs[102:]))
    torch.manual_seed(ws)
    model=MiniGPT()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    start=time.perf_counter()
    def acc(d):
        return float((model(d[:,:-1])[:,-1].argmax(-1)==d[:,-1]).float().mean())
    for step in range(a.steps+1):
        if step:
            b=train[torch.randint(len(train),(a.batch,))]
            logits=model(b[:,:-1])
            loss=F.cross_entropy(logits.reshape(-1,32),b[:,1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        if step%a.interval and step!=a.steps: continue
        model.eval()
        with torch.no_grad():
            x=test[:,:-1]; t=x.shape[1]
            h=model.emb(x)+model.pos(torch.arange(t))
            mask=torch.ones(t,t,dtype=torch.bool).triu(1)
            ranks=[]; ent=[]
            for layer in model.blocks.layers:
                q=layer.norm1(h)
                _,w=layer.self_attn(q,q,q,attn_mask=mask,need_weights=True,average_attn_weights=False)
                ent.append(float(-(w*w.clamp_min(1e-12).log()).sum(-1).mean()))
                h=layer(h,src_mask=mask)
                ranks.append(geometry(h[:,-1]))
            base=acc(test)
            row=dict(data_seed=ds,weight_seed=ws,mode=mode,step=step,train_accuracy=acc(train),test_accuracy=base,embedding_rank=geometry(model.emb.weight[:16]),harmonic_alignment=alignment(model.emb.weight[:16],inv),layer_ranks=ranks,attention_entropy=ent,weight_norm=float(torch.sqrt(sum(v.square().sum() for v in model.parameters()))),seconds=time.perf_counter()-start)
            if step==a.steps:
                # Remove each entire attention output temporarily; compare with intact model.
                drops=[]
                for layer in model.blocks.layers:
                    w=layer.self_attn.out_proj.weight; b=layer.self_attn.out_proj.bias
                    old=w.clone(); oldb=b.clone()
                    w.zero_(); b.zero_()
                    drops.append(base-acc(test))
                    w.copy_(old); b.copy_(oldb)
                row['attention_ablation_drop']=drops
                if a.checkpoints:
                    Path(a.checkpoints).mkdir(exist_ok=True,parents=True)
                    torch.save(model.state_dict(),Path(a.checkpoints)/f'{mode}_{ds}_{ws}.pt')
            print(json.dumps(row),flush=True)
            with open(a.output,'a') as f: f.write(json.dumps(row)+'\n')
        model.train()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--interval',type=int,default=500)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--data-seeds',type=int,default=3)
    p.add_argument('--weight-seeds',type=int,default=3)
    p.add_argument('--modes',default='structured,random')
    p.add_argument('--output',default='e02.jsonl')
    p.add_argument('--checkpoints',default='')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    Path(a.output).write_text('')
    for ds in range(a.data_seeds):
        for ws in range(a.weight_seeds):
            for mode in a.modes.split(','): run(a,ds,ws,mode)
