import argparse, math, time, json, hashlib, statistics, re
from pathlib import Path
import urllib.request
import torch
from torch import nn
import torch.nn.functional as F

class LM(nn.Module):
    def __init__(self,v,d=64,t=32):
        super().__init__()
        self.e=nn.Embedding(v,d);self.p=nn.Embedding(t,d)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(d,4,2*d,0,batch_first=True,norm_first=True) for _ in range(2)])
        self.head=nn.Linear(d,v)
    def forward(self,x,hidden=False):
        h=self.e(x)+self.p(torch.arange(x.size(1),device=x.device))
        mask=torch.ones(x.size(1),x.size(1),dtype=torch.bool,device=x.device).triu(1)
        for l in self.layers:h=l(h,src_mask=mask)
        return h if hidden else self.head(h)

def corpus(path):
    p=Path(path)
    if not p.exists():
        req=urllib.request.Request('https://www.gutenberg.org/cache/epub/11/pg11.txt',headers={'User-Agent':'CON research benchmark'})
        p.write_bytes(urllib.request.urlopen(req,timeout=60).read())
    raw=p.read_text(encoding='utf-8-sig')
    raw=re.split(r'\*\*\* START OF THE PROJECT GUTENBERG EBOOK[^\n]*\*\*\*',raw,maxsplit=1)[-1]
    raw=re.split(r'\*\*\* END OF THE PROJECT GUTENBERG EBOOK',raw,maxsplit=1)[0]
    raw=re.sub(r'\s+',' ',raw.lower()).strip()
    n=len(raw);parts=[raw[:int(.8*n)],raw[int(.8*n):int(.9*n)],raw[int(.9*n):]]
    vocab=sorted(set(parts[0]));lookup={c:i for i,c in enumerate(vocab)}
    return [torch.tensor([lookup.get(c,len(vocab)) for c in p]) for p in parts],len(vocab)+1,hashlib.sha256(raw.encode()).hexdigest()

def batch(data,idx,t):
    a=data[idx[:,None]+torch.arange(t+1)]
    return a[:,:-1],a[:,1:]

@torch.no_grad()
def evaluate(m,data,t):
    loss=correct=count=0
    starts=torch.arange(0,len(data)-t,t)
    for ids in starts.split(64):
        x,y=batch(data,ids,t);z=m(x)
        loss+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'))
        correct+=int((z.argmax(-1)==y).sum());count+=y.numel()
    return dict(nll=loss/count,ppl=math.exp(loss/count),acc=correct/count)

@torch.no_grad()
def acquire(m,data,v,a,mode,seed):
    # Directed empirical constraints: conditional next/previous character distributions.
    counts=torch.bincount(data[:-1]*v+data[1:],minlength=v*v).reshape(v,v).float()
    p=(counts+.1)/(counts.sum(1,keepdim=True)+.1*v)
    if mode=='bigram':return p
    # Context relation profiles, learned from train only, at four distances.
    blocks=[]
    for lag in (1,2,3,4):
        c=torch.bincount(data[:-lag]*v+data[lag:],minlength=v*v).reshape(v,v).float()
        for q in (c,c.T):
            q=(q+.1)/(q.sum(1,keepdim=True)+.1*v)
            blocks.append(q.sqrt())
    z=torch.cat(blocks,1);z-=z.mean(0)
    u,s,_=torch.linalg.svd(z,full_matrices=False)
    k=min(32,int((s>1e-5*s.max()).sum()))
    basis=torch.linalg.qr(torch.randn(64,64,generator=torch.Generator().manual_seed(seed+800))).Q[:k]
    z=(u[:,:k]*s[:k])@basis
    if mode=='shuffled':z=z[torch.randperm(v,generator=torch.Generator().manual_seed(seed+700))]
    m.e.weight.copy_(z/z.square().mean().sqrt().clamp_min(1e-8)*m.e.weight.square().mean().sqrt())
    if mode=='geometry':return p
    # Compile a shared output map to empirical conditional log probabilities,
    # using only observed training prefixes and their last-character relations.
    # No validation/test tokens are used in fitting.
    g=torch.Generator().manual_seed(seed+600)
    starts=torch.randperm(len(data)-a.context,generator=g)[:a.compile_windows]
    gram=torch.zeros(65,65);rhs=torch.zeros(65,v)
    for ids in starts.split(32):
        x,y=batch(data,ids,a.context)
        h=m(x,True).reshape(-1,64)
        h=torch.cat([h,torch.ones(len(h),1)],1)
        target=p[x.flatten()].log()
        gram+=h.T@h;rhs+=h.T@target
    w=torch.linalg.solve(gram+.1*torch.eye(65),rhs)
    m.head.weight.copy_(w[:-1].T);m.head.bias.copy_(w[-1])
    return p

def run(seed,mode,data,v,a):
    train,val,test=data
    torch.manual_seed(seed+100)
    start=time.perf_counter();m=LM(v,t=a.context)
    if mode!='random':acquire(m,train,v,a,mode,seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    prep=time.perf_counter()-start
    g=torch.Generator().manual_seed(seed+200)
    history=[];compute=prep
    for step in range(a.steps+1):
        if step:
            t=time.perf_counter()
            x,y=batch(train,torch.randint(len(train)-a.context,(a.batch,),generator=g),a.context)
            loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
            opt.zero_grad();loss.backward();opt.step()
            compute+=time.perf_counter()-t
        if step not in (0,1,2,5,10,20,50) and step%a.every and step!=a.steps:continue
        t=time.perf_counter();metrics=evaluate(m,val,a.context)
        wall=time.perf_counter()-start
        history.append(dict(step=step,compute=compute,wall=wall,**metrics))
        # Store checkpoints for final comparison without test-driven selection.
        if metrics['nll']<=a.target and not any('target_test' in h for h in history):
            history[-1]['target_test']=evaluate(m,test,a.context)
        print(json.dumps(dict(seed=seed,mode=mode,**history[-1])),flush=True)
    return dict(seed=seed,mode=mode,params=sum(p.numel() for p in m.parameters()),prep=prep,history=history,final_test=evaluate(m,test,a.context))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--text',default='alice.txt');p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=3);p.add_argument('--seed-start',type=int,default=80)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--context',type=int,default=32)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--every',type=int,default=50)
    p.add_argument('--compile-windows',type=int,default=256)
    p.add_argument('--target',type=float,default=2.5,help='Fixed validation NLL in nats')
    p.add_argument('--output',default='e20.json')
    a=p.parse_args();torch.set_num_threads(a.threads)
    data,v,digest=corpus(a.text)
    print('DATA',digest,[len(d) for d in data],v,flush=True)
    # Non-neural statistical control, no gradient steps.
    t=time.perf_counter()
    c=torch.bincount(data[0][:-1]*v+data[0][1:],minlength=v*v).reshape(v,v).float()
    prob=(c+.1)/(c.sum(1,keepdim=True)+.1*v)
    print('BIGRAM',json.dumps(dict(prep=time.perf_counter()-t,validation_nll=float(-prob[data[1][:-1],data[1][1:]].log().mean()),test_nll=float(-prob[data[2][:-1],data[2][1:]].log().mean()))),flush=True)
    modes=['random','geometry','compiler','shuffled'];rs=[]
    for i,seed in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
            rs.append(run(seed,mode,data,v,a))
            Path(a.output).write_text(json.dumps(dict(config=vars(a),digest=digest,results=rs),indent=2))
    for mode in modes:
        runs=[r for r in rs if r['mode']==mode]
        hits=[next((h for h in r['history'] if h['nll']<=a.target),None) for r in runs]
        valid=[h for h in hits if h is not None]
        print('SUMMARY',mode,'params',runs[0]['params'],'reached',len(valid),'/',len(runs),'mean_compute',statistics.mean(h['compute'] for h in valid) if valid else None,'mean_wall',statistics.mean(h['wall'] for h in valid) if valid else None,'final_test_nll',statistics.mean(r['final_test']['nll'] for r in runs),flush=True)
    for mode in modes[1:]:
        pairs=[]
        for seed in range(a.seed_start,a.seed_start+a.seeds):
            b,c=[next(r for r in rs if r['seed']==seed and r['mode']==m) for m in ('random',mode)]
            bh,ch=[next((h for h in r['history'] if h['nll']<=a.target),None) for r in (b,c)]
            if bh and ch:pairs.append((bh,ch))
        print('PAIRED',mode,'complete',len(pairs),'speedup',sum(b['compute'] for b,c in pairs)/sum(c['compute'] for b,c in pairs) if pairs else None,'test_nll_at_target',[(b['target_test']['nll'],c['target_test']['nll']) for b,c in pairs],flush=True)

if __name__=='__main__':main()
