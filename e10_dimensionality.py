import argparse,random,json,time,statistics
import torch
from torch import nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self,depth):
        super().__init__()
        self.e=nn.Embedding(128,48)
        self.p=nn.Embedding(2,48)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(48,4,96,0,batch_first=True,norm_first=True) for _ in range(depth)])
        self.head=nn.Linear(48,128)
    def forward(self,x,states=False):
        h=self.e(x)+self.p(torch.arange(x.shape[1])); hs=[h]
        mask=torch.ones(x.shape[1],x.shape[1],dtype=torch.bool).triu(1)
        for l in self.layers:
            h=l(h,src_mask=mask);hs.append(h)
        return hs if states else self.head(h)

def run(seed,k,depth,mode,a):
    rng=random.Random(seed)
    ids=list(range(32));rng.shuffle(ids)
    held=set(rng.sample(range(32),8))
    # Independent balanced bits, or a random balanced partition with
    # exactly the same class sizes and number of independent labels.
    codes=list(range(32))
    if mode=='partition':rng.shuffle(codes)
    labels=torch.tensor([[codes[i]>>j&1 for j in range(k)] for i in range(32)])
    contexts=[c%k for c in range(32)]
    def row(i,c):return [ids[i],32+c,64+2*c+int(labels[i,contexts[c]])]
    # Hold out exactly one context per object, with identical split
    # across all conditions. Every attribute remains observable.
    train=torch.tensor([row(i,c) for i in range(32) for c in range(32) if not(i in held and c==0)])
    test=torch.tensor([row(i,0) for i in sorted(held)])
    torch.manual_seed(seed+100)
    m=Model(depth);opt=torch.optim.AdamW(m.parameters(),lr=.002)
    gen=torch.Generator().manual_seed(seed+200)
    entities=torch.tensor(ids).view(-1,1)
    cls=torch.tensor([codes[i]%(2**k) for i in range(32)])
    same=cls[:,None]==cls[None,:]
    eye=torch.eye(32,dtype=torch.bool)
    def diag(h):
        z=h-h.mean(0)
        s=torch.linalg.svdvals(z).square()
        p=s/s.sum().clamp_min(1e-12)
        rank=float(torch.exp(-(p*p.clamp_min(1e-12).log()).sum()))
        rank90=int((p.cumsum(0)<.9).sum())+1
        d=torch.cdist(z,z)
        within=float(d[same & ~eye].mean()) if (same & ~eye).any() else None
        between=float(d[~same].mean())
        nearest=d.masked_fill(eye,float('inf')).argmin(1)
        purity=float((cls[nearest]==cls).float().mean()) if k<5 else None
        # Count connected components at a fixed relative distance threshold.
        adj=d<=.2*float(d[~eye].median())
        remaining=set(range(32)); clusters=0
        while remaining:
            stack=[remaining.pop()];clusters+=1
            while stack:
                v=stack.pop()
                new=remaining.intersection(torch.where(adj[v])[0].tolist())
                remaining.difference_update(new);stack.extend(new)
        # Recover object identity by matching residuals after class centering
        # between singleton and context-conditioned representations separately below.
        # Here report within-class residual energy, not identity accuracy.
        residual=torch.stack([z[i]-z[same[i]].mean(0) for i in range(32)])
        residual_ratio=float(residual.square().sum()/z.square().sum().clamp_min(1e-12))
        # Attribute analogies: train offsets on non-held objects, test exact
        # counterpart retrieval on held objects, using full five-bit identity.
        inv={c:i for i,c in enumerate(codes)}
        geo=[];correct=total=0
        for j in range(k):
            pairs=[(i,inv[codes[i]|(1<<j)]) for i in range(32) if not(codes[i]>>j&1)]
            ds=F.normalize(torch.stack([z[v]-z[u] for u,v in pairs]),dim=-1)
            geo.append(float((ds@ds.T).triu(1).sum()/120))
            ref=[z[v]-z[u] for u,v in pairs if u not in held and v not in held]
            if not ref:continue
            off=torch.stack(ref).mean(0)
            for u,v in pairs:
                if (u in held)==(v in held):continue
                src,dst,sign=(u,v,1) if v in held else (v,u,-1)
                sim=F.cosine_similarity(z,(z[src]+sign*off)[None],dim=-1);sim[src]=-2
                correct+=int(sim.argmax()==dst);total+=1
        return dict(rank=rank,rank90=rank90,within=within,between=between,purity=purity,clusters=clusters,residual_ratio=residual_ratio,geometry=statistics.mean(geo),analogy=correct/max(total,1))
    def acc(d):return float((m(d[:,:2])[:,-1].argmax(-1)==d[:,2]).float().mean())
    hits={};start=time.perf_counter()
    for step in range(a.steps+1):
        if step:
            b=train[torch.randint(len(train),(32,),generator=gen)]
            loss=F.cross_entropy(m(b[:,:2])[:,-1],b[:,2])
            opt.zero_grad();loss.backward();opt.step()
        if step%a.interval and step!=a.steps:continue
        with torch.no_grad():
            tr=acc(train);te=acc(test);layers=[diag(h[:,0]) for h in m(entities,True)]
        for name,v,q in [('train95',tr,.95),('test80',te,.8),('test100',te,1.)]:
            if v>=q and name not in hits:hits[name]=dict(step=step,tokens=step*64,seconds=time.perf_counter()-start)
        rowout=dict(seed=seed,k=k,depth=depth,mode=mode,step=step,train=tr,test=te,layers=layers,hits=hits.copy(),seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in m.parameters()))
        with open(a.output,'a') as f:f.write(json.dumps(rowout)+'\n')
    print(json.dumps(rowout),flush=True)
    return rowout

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--interval',type=int,default=100)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--depths',default='2')
    p.add_argument('--properties',default='1,2,3,4,5')
    p.add_argument('--modes',default='bits')
    p.add_argument('--output',default='e10.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    open(a.output,'w').close()
    for mode in a.modes.split(','):
        for depth in map(int,a.depths.split(',')):
            for k in map(int,a.properties.split(',')):
                rs=[run(s,k,depth,mode,a) for s in range(a.seeds)]
                out=dict(mode=mode,depth=depth,k=k,test=statistics.mean(r['test'] for r in rs))
                for key in ['rank','rank90','within','between','purity','clusters','residual_ratio','geometry','analogy']:
                    vals=[r['layers'][-1][key] for r in rs if r['layers'][-1][key] is not None]
                    out[key]=statistics.mean(vals) if vals else None
                for key in ['train95','test80','test100']:
                    h=[r['hits'][key]['step'] for r in rs if key in r['hits']]
                    out[key]=dict(reached=len(h),mean_steps=statistics.mean(h) if h else None)
                print('SUMMARY',json.dumps(out),flush=True)
